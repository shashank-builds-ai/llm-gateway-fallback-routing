"""The FastAPI application: auth, limits, routing, accounting, metrics."""

from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from llm_gateway import __version__
from llm_gateway.budget import BudgetLedger, token_cost
from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import GatewayConfig, TeamConfig, hash_api_key, load_config
from llm_gateway.errors import AllProvidersFailed, BudgetExceeded, UnknownRoute
from llm_gateway.metrics import Metrics
from llm_gateway.models import ChatRequest
from llm_gateway.providers import build_provider
from llm_gateway.providers.base import Provider
from llm_gateway.rate_limit import RateLimiter, TokenBucket
from llm_gateway.routing import ProviderBinding, Router

logger = logging.getLogger("llm_gateway")


def create_app(
    config: GatewayConfig | None = None,
    provider_overrides: dict[str, Provider] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the app. Without ``config``, reads the file named by GATEWAY_CONFIG.

    ``provider_overrides`` and ``clock`` exist for tests and the offline
    demo; normal runs build adapters from config and the environment.
    """
    if config is None:
        path = os.environ.get("GATEWAY_CONFIG")
        if not path:
            raise ValueError("set GATEWAY_CONFIG to a config JSON file (see config.example.json)")
        config = load_config(path)
    overrides = provider_overrides or {}
    metrics = Metrics()
    bindings = {
        p.name: ProviderBinding(
            config=p,
            provider=overrides.get(p.name) or build_provider(p),
            breaker=CircuitBreaker(
                failure_threshold=config.resilience.breaker_failure_threshold,
                reset_seconds=config.resilience.breaker_reset_seconds,
                clock=clock,
            ),
        )
        for p in config.providers
    }
    router = Router(bindings, config.routes, config.resilience, metrics)
    ledger = BudgetLedger({t.id: t.budget_usd for t in config.teams})
    limiter = RateLimiter(
        {
            t.id: TokenBucket(t.rate_limit.capacity, t.rate_limit.refill_per_second, clock=clock)
            for t in config.teams
        }
    )
    teams = list(config.teams)

    app = FastAPI(title="LLM Gateway", version=__version__)
    app.state.router = router
    app.state.ledger = ledger
    app.state.metrics = metrics

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        trace_id = uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.trace_id = trace_id
        started = time.monotonic()
        response = await call_next(request)
        elapsed = time.monotonic() - started
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "trace_id": trace_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_seconds": round(elapsed, 6),
                }
            )
        )
        return response

    def authenticate(authorization: str | None) -> TeamConfig:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer API key")
        presented = hash_api_key(authorization.removeprefix("Bearer ").strip())
        for team in teams:
            if hmac.compare_digest(presented, team.api_key_sha256):
                return team
        raise HTTPException(status_code=401, detail="unknown API key")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "routes": sorted(config.routes),
            "breakers": router.breaker_states(),
            "health": {name: h.to_dict() for name, h in router.provider_health().items()},
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics_endpoint() -> PlainTextResponse:
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/usage")
    async def usage(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        team = authenticate(authorization)
        return {"team": team.id, **ledger.snapshot(team.id)}

    @app.post("/v1/chat/completions")
    async def chat(
        body: ChatRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Any:
        team = authenticate(authorization)
        started = time.monotonic()

        def finish(outcome: str) -> None:
            metrics.inc("llm_gateway_chat_requests_total", team=team.id, outcome=outcome)
            metrics.inc("llm_gateway_chat_latency_seconds_sum", time.monotonic() - started)
            metrics.inc("llm_gateway_chat_latency_seconds_count")

        try:
            estimate = router.estimate_cost(body.model, body)
        except UnknownRoute as exc:
            finish("unknown_route")
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        allowed, retry_after = limiter.check(team.id)
        if not allowed:
            finish("rate_limited")
            return JSONResponse(
                status_code=429,
                content={"detail": "rate limit exceeded", "retry_after_seconds": retry_after},
                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
            )

        try:
            reservation = ledger.reserve(team.id, estimate)
        except BudgetExceeded as exc:
            finish("budget_exceeded")
            raise HTTPException(status_code=402, detail=str(exc)) from exc

        try:
            routed = await router.complete(body.model, body)
        except AllProvidersFailed as exc:
            ledger.release(reservation)
            finish("all_providers_failed")
            return JSONResponse(
                status_code=502,
                content={"detail": str(exc), "attempts": exc.attempts},
            )
        except BaseException:
            ledger.release(reservation)
            raise

        binding = bindings[routed.provider_name]
        actual = token_cost(
            routed.result.prompt_tokens,
            routed.result.completion_tokens,
            binding.config.input_usd_per_1k_tokens,
            binding.config.output_usd_per_1k_tokens,
        )
        ledger.commit(reservation, actual)
        metrics.inc(
            "llm_gateway_tokens_total", float(routed.result.prompt_tokens),
            team=team.id, provider=routed.provider_name, direction="input",
        )
        metrics.inc(
            "llm_gateway_tokens_total", float(routed.result.completion_tokens),
            team=team.id, provider=routed.provider_name, direction="output",
        )
        metrics.inc(
            "llm_gateway_cost_usd_total", float(actual),
            team=team.id, provider=routed.provider_name,
        )
        finish("success")
        logger.info(
            json.dumps(
                {
                    "event": "chat_completed",
                    "request_id": request.state.request_id,
                    "trace_id": request.state.trace_id,
                    "team": team.id,
                    "provider": routed.provider_name,
                    "attempts": len(routed.attempts),
                    "cost_usd": str(actual),
                }
            )
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": routed.result.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": routed.result.content},
                    "finish_reason": routed.result.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": routed.result.prompt_tokens,
                "completion_tokens": routed.result.completion_tokens,
                "total_tokens": routed.result.prompt_tokens + routed.result.completion_tokens,
            },
            "gateway": {
                "provider": routed.provider_name,
                "attempts": routed.attempts,
                "cost_usd": float(actual),
                "request_id": request.state.request_id,
                "trace_id": request.state.trace_id,
            },
        }

    return app
