"""Ordered fallback routing with retries, timeouts, and circuit breakers.

For each provider in a route, in order: skip it if its breaker is open,
otherwise try it up to ``max_attempts_per_provider`` times (retryable
errors only, exponential backoff, a hard timeout per attempt). The
first success wins. Charging happens outside this module, once, against
the single budget reservation the caller made — so however many attempts
a request takes, the team pays only for the answer it got.

Every attempt also feeds a :class:`~llm_gateway.health.HealthTracker`
(EWMA latency + error rate), exposed via ``provider_health()`` and as a
Prometheus gauge. Routing order is the configured order unless
``order_by_health=True``, in which case each request tries providers
healthiest-first (ties keep the configured order).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal

from llm_gateway.budget import token_cost
from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import ProviderConfig, ResilienceConfig
from llm_gateway.errors import AllProvidersFailed, ProviderError, UnknownRoute
from llm_gateway.health import HealthTracker, ProviderHealth
from llm_gateway.metrics import Metrics
from llm_gateway.models import ChatRequest, ProviderResult
from llm_gateway.providers.base import Provider


@dataclass
class ProviderBinding:
    config: ProviderConfig
    provider: Provider
    breaker: CircuitBreaker


@dataclass
class RoutedResult:
    result: ProviderResult
    provider_name: str
    attempts: list[dict[str, str]] = field(default_factory=list)


class Router:
    def __init__(
        self,
        bindings: dict[str, ProviderBinding],
        routes: dict[str, list[str]],
        resilience: ResilienceConfig,
        metrics: Metrics,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        health: HealthTracker | None = None,
        order_by_health: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._bindings = bindings
        self._routes = routes
        self._resilience = resilience
        self._metrics = metrics
        self._sleep = sleep
        self.health = health or HealthTracker()
        self._order_by_health = order_by_health
        self._clock = clock

    def chain(self, route: str) -> list[ProviderBinding]:
        """The route's providers in configured order."""
        if route not in self._routes:
            raise UnknownRoute(f"no route configured for model {route!r}")
        return [self._bindings[name] for name in self._routes[route]]

    def provider_health(self) -> dict[str, ProviderHealth]:
        """Health snapshot for every configured provider (prior if unseen)."""
        return {name: self.health.health(name) for name in self._bindings}

    def health_ranking(self, route: str) -> list[str]:
        """The route's provider names, healthiest first."""
        return self.health.ranking([b.config.name for b in self.chain(route)])

    def _ordered_chain(self, route: str) -> list[ProviderBinding]:
        chain = self.chain(route)
        if not self._order_by_health:
            return chain
        by_name = {b.config.name: b for b in chain}
        return [by_name[name] for name in self.health_ranking(route)]

    def estimate_cost(self, route: str, request: ChatRequest) -> Decimal:
        """Worst case across the route: priciest provider, full max_tokens.

        Reserving the priciest provider's estimate means a fallback does
        not change what was held against the budget. The trade-offs: a
        nearly-exhausted budget can reject requests a cheaper provider
        could have served, and because prompt tokens are estimated by
        whitespace, the actual charge can still differ from the hold.
        """
        return max(
            token_cost(
                request.estimated_prompt_tokens(),
                request.max_tokens,
                b.config.input_usd_per_1k_tokens,
                b.config.output_usd_per_1k_tokens,
            )
            for b in self.chain(route)
        )

    def breaker_states(self) -> dict[str, str]:
        return {name: b.breaker.state.value for name, b in self._bindings.items()}

    async def complete(self, route: str, request: ChatRequest) -> RoutedResult:
        attempts: list[dict[str, str]] = []
        for binding in self._ordered_chain(route):
            name = binding.config.name
            if not binding.breaker.allow_request():
                self._metrics.inc("llm_gateway_provider_skipped_total", provider=name)
                attempts.append({"provider": name, "outcome": "skipped_circuit_open"})
                continue
            result = await self._try_provider(binding, request, attempts)
            if result is not None:
                binding.breaker.record_success()
                return RoutedResult(result=result, provider_name=name, attempts=attempts)
            binding.breaker.record_failure()
        raise AllProvidersFailed(route, attempts)

    async def _try_provider(
        self,
        binding: ProviderBinding,
        request: ChatRequest,
        attempts: list[dict[str, str]],
    ) -> ProviderResult | None:
        name = binding.config.name
        for attempt in range(1, self._resilience.max_attempts_per_provider + 1):
            started = self._clock()
            try:
                result = await asyncio.wait_for(
                    binding.provider.complete(request),
                    timeout=self._resilience.timeout_seconds,
                )
            except (TimeoutError, asyncio.TimeoutError):
                error = ProviderError(f"{name} exceeded gateway timeout", retryable=True)
            except ProviderError as exc:
                error = exc
            else:
                self._record_health(name, started, success=True)
                self._metrics.inc(
                    "llm_gateway_provider_attempts_total", provider=name, outcome="success"
                )
                attempts.append({"provider": name, "outcome": "success"})
                return result
            self._record_health(name, started, success=False)
            self._metrics.inc(
                "llm_gateway_provider_attempts_total", provider=name, outcome="failure"
            )
            attempts.append({"provider": name, "outcome": "failure", "error": str(error)})
            if not error.retryable or attempt == self._resilience.max_attempts_per_provider:
                return None
            await self._sleep(self._resilience.backoff_seconds * 2 ** (attempt - 1))
        return None

    def _record_health(self, name: str, started: float, *, success: bool) -> None:
        health = self.health.record(
            name, latency_seconds=max(0.0, self._clock() - started), success=success
        )
        self._metrics.set_gauge(
            "llm_gateway_provider_health_score", health.score, provider=name
        )
