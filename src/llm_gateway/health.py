"""Per-provider health scoring from EWMA latency and error rate.

The circuit breaker answers "is this provider down?" with a hard yes/no.
Health scoring answers the softer question -- "how well is it doing
lately?" -- as a number in [0, 1] that routing can rank by and
dashboards can graph.

Each recorded attempt updates two exponentially weighted moving
averages (``alpha`` is the weight of the newest sample): latency in
seconds and error rate (1 for a failure, 0 for a success). The observed
score blends them::

    observed = error_weight * (1 - ewma_error_rate)
             + (1 - error_weight) / (1 + ewma_latency / latency_budget)

so a provider at the latency budget keeps half its latency component,
and errors dominate by default (``error_weight=0.7``): a fast provider
that fails is worse than a slow one that answers.

A handful of samples should not crown or condemn a provider, so the
reported score is shrunk toward a neutral prior until evidence accrues::

    score = (n / (n + prior_weight)) * observed
          + (prior_weight / (n + prior_weight)) * prior_score

With no samples at all a provider scores exactly ``prior_score`` --
unknown, neither preferred nor avoided.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderHealth:
    """An immutable snapshot of one provider's health."""

    name: str
    samples: int
    successes: int
    failures: int
    ewma_latency_seconds: float | None  # None until the first sample
    ewma_error_rate: float
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "samples": self.samples,
            "successes": self.successes,
            "failures": self.failures,
            "ewma_latency_seconds": self.ewma_latency_seconds,
            "ewma_error_rate": self.ewma_error_rate,
            "score": self.score,
        }


@dataclass
class _ProviderState:
    samples: int = 0
    successes: int = 0
    failures: int = 0
    ewma_latency_seconds: float | None = None
    ewma_error_rate: float = 0.0


class HealthTracker:
    """Thread-safe EWMA health tracking, one entry per provider name."""

    def __init__(
        self,
        *,
        alpha: float = 0.2,
        latency_budget_seconds: float = 2.0,
        error_weight: float = 0.7,
        prior_score: float = 0.5,
        prior_weight: float = 5.0,
    ) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if latency_budget_seconds <= 0:
            raise ValueError("latency_budget_seconds must be positive")
        if not 0 <= error_weight <= 1:
            raise ValueError("error_weight must be in [0, 1]")
        if not 0 <= prior_score <= 1:
            raise ValueError("prior_score must be in [0, 1]")
        if prior_weight < 0:
            raise ValueError("prior_weight must be non-negative")
        self.alpha = alpha
        self.latency_budget_seconds = latency_budget_seconds
        self.error_weight = error_weight
        self.prior_score = prior_score
        self.prior_weight = prior_weight
        self._states: dict[str, _ProviderState] = {}
        self._lock = threading.Lock()

    def record(self, name: str, *, latency_seconds: float, success: bool) -> ProviderHealth:
        """Fold one attempt into the provider's averages; return its health."""
        if latency_seconds < 0:
            raise ValueError("latency_seconds must be non-negative")
        with self._lock:
            state = self._states.setdefault(name, _ProviderState())
            error = 0.0 if success else 1.0
            if state.samples == 0:
                state.ewma_latency_seconds = latency_seconds
                state.ewma_error_rate = error
            else:
                a = self.alpha
                assert state.ewma_latency_seconds is not None
                state.ewma_latency_seconds = a * latency_seconds + (1 - a) * state.ewma_latency_seconds
                state.ewma_error_rate = a * error + (1 - a) * state.ewma_error_rate
            state.samples += 1
            if success:
                state.successes += 1
            else:
                state.failures += 1
            return self._snapshot(name, state)

    def health(self, name: str) -> ProviderHealth:
        """Current health; an unseen provider reports the neutral prior."""
        with self._lock:
            return self._snapshot(name, self._states.get(name, _ProviderState()))

    def score(self, name: str) -> float:
        return self.health(name).score

    def snapshot(self) -> dict[str, ProviderHealth]:
        """Health of every provider seen so far, keyed by name."""
        with self._lock:
            return {name: self._snapshot(name, state) for name, state in self._states.items()}

    def ranking(self, names: list[str] | None = None) -> list[str]:
        """Provider names healthiest-first; ties keep the input order.

        With ``names=None`` every tracked provider is ranked. Passing a
        route's configured order therefore only reorders providers when
        health evidence actually separates them.
        """
        candidates = list(self.snapshot()) if names is None else list(names)
        scores = {name: self.score(name) for name in candidates}
        return sorted(candidates, key=lambda name: -scores[name])

    def reset(self, name: str | None = None) -> None:
        """Forget one provider's history, or all of it."""
        with self._lock:
            if name is None:
                self._states.clear()
            else:
                self._states.pop(name, None)

    def _snapshot(self, name: str, state: _ProviderState) -> ProviderHealth:
        return ProviderHealth(
            name=name,
            samples=state.samples,
            successes=state.successes,
            failures=state.failures,
            ewma_latency_seconds=state.ewma_latency_seconds,
            ewma_error_rate=state.ewma_error_rate,
            score=self._score(state),
        )

    def _score(self, state: _ProviderState) -> float:
        if state.samples == 0 or state.ewma_latency_seconds is None:
            return self.prior_score
        latency_component = 1.0 / (1.0 + state.ewma_latency_seconds / self.latency_budget_seconds)
        observed = (
            self.error_weight * (1.0 - state.ewma_error_rate)
            + (1.0 - self.error_weight) * latency_component
        )
        n = state.samples
        return (n / (n + self.prior_weight)) * observed + (
            self.prior_weight / (n + self.prior_weight)
        ) * self.prior_score
