from __future__ import annotations

import asyncio

import pytest

from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import ProviderConfig, ResilienceConfig
from llm_gateway.errors import ProviderError
from llm_gateway.health import HealthTracker
from llm_gateway.metrics import Metrics
from llm_gateway.models import ChatRequest, Message
from llm_gateway.routing import ProviderBinding, Router
from tests.conftest import ScriptedProvider, result

REQUEST = ChatRequest(messages=[Message(role="user", content="hi")])


def test_unseen_provider_reports_neutral_prior():
    tracker = HealthTracker()
    health = tracker.health("ghost")
    assert health.samples == 0
    assert health.ewma_latency_seconds is None
    assert health.score == 0.5
    assert tracker.snapshot() == {}


def test_ewma_latency_and_error_rate_math():
    tracker = HealthTracker(alpha=0.5, prior_weight=0.0)
    tracker.record("a", latency_seconds=1.0, success=True)
    health = tracker.record("a", latency_seconds=3.0, success=False)
    assert health.samples == 2
    assert (health.successes, health.failures) == (1, 1)
    assert health.ewma_latency_seconds == pytest.approx(2.0)  # .5*3 + .5*1
    assert health.ewma_error_rate == pytest.approx(0.5)  # .5*1 + .5*0


def test_errors_hurt_more_than_latency():
    tracker = HealthTracker(alpha=1.0, prior_weight=0.0, latency_budget_seconds=2.0)
    fast_but_failing = tracker.record("fast", latency_seconds=0.1, success=False)
    slow_but_solid = tracker.record("slow", latency_seconds=4.0, success=True)
    assert slow_but_solid.score > fast_but_failing.score
    # At exactly the latency budget, half the latency component remains.
    at_budget = tracker.record("budget", latency_seconds=2.0, success=True)
    assert at_budget.score == pytest.approx(0.7 + 0.3 * 0.5)


def test_prior_shrinkage_and_recovery():
    tracker = HealthTracker(alpha=0.5)  # prior 0.5, prior_weight 5
    one_good = tracker.record("a", latency_seconds=0.0, success=True)
    assert 0.5 < one_good.score < 0.65  # one sample barely moves the prior
    for _ in range(50):
        health = tracker.record("a", latency_seconds=0.0, success=True)
    assert health.score > 0.95  # sustained evidence wins
    for _ in range(50):
        health = tracker.record("a", latency_seconds=0.0, success=False)
    assert health.score < 0.35  # and sustained failure drags it back down


def test_ranking_is_healthiest_first_and_stable_on_ties():
    tracker = HealthTracker(alpha=1.0, prior_weight=0.0)
    tracker.record("bad", latency_seconds=0.1, success=False)
    tracker.record("good", latency_seconds=0.1, success=True)
    assert tracker.ranking(["bad", "unknown", "good"]) == ["good", "unknown", "bad"]
    # No evidence anywhere: configured order is preserved exactly.
    assert HealthTracker().ranking(["x", "y", "z"]) == ["x", "y", "z"]


def test_validation_and_reset():
    with pytest.raises(ValueError):
        HealthTracker(alpha=0.0)
    with pytest.raises(ValueError):
        HealthTracker(latency_budget_seconds=0.0)
    with pytest.raises(ValueError):
        HealthTracker(error_weight=1.5)
    tracker = HealthTracker()
    with pytest.raises(ValueError):
        tracker.record("a", latency_seconds=-1.0, success=True)
    tracker.record("a", latency_seconds=0.1, success=True)
    tracker.record("b", latency_seconds=0.1, success=True)
    tracker.reset("a")
    assert set(tracker.snapshot()) == {"b"}
    tracker.reset()
    assert tracker.snapshot() == {}


def _router(providers, *, order_by_health=False, health=None):
    bindings = {
        name: ProviderBinding(
            config=ProviderConfig(name=name, kind="echo", model="m"),
            provider=provider,
            breaker=CircuitBreaker(failure_threshold=99),
        )
        for name, provider in providers.items()
    }
    metrics = Metrics()
    router = Router(
        bindings,
        {"default": list(providers)},
        ResilienceConfig(max_attempts_per_provider=1, backoff_seconds=0.0),
        metrics,
        health=health,
        order_by_health=order_by_health,
    )
    return router, metrics


def test_router_records_health_and_gauge_without_reordering_by_default():
    down = ProviderError("down", retryable=True)
    router, metrics = _router(
        {"primary": ScriptedProvider([down]), "fallback": ScriptedProvider([result()])}
    )
    routed = asyncio.run(router.complete("default", REQUEST))
    assert routed.provider_name == "fallback"
    health = router.provider_health()
    assert health["primary"].failures == 1
    assert health["fallback"].successes == 1
    assert health["fallback"].score > health["primary"].score
    assert router.health_ranking("default") == ["fallback", "primary"]
    text = metrics.render()
    assert "# TYPE llm_gateway_provider_health_score gauge" in text
    assert 'llm_gateway_provider_health_score{provider="primary"}' in text
    # Configured order still wins when health ordering is off.
    assert [b.config.name for b in router.chain("default")] == ["primary", "fallback"]


def test_order_by_health_tries_healthiest_first():
    health = HealthTracker(alpha=1.0, prior_weight=0.0)
    health.record("primary", latency_seconds=0.1, success=False)
    health.record("fallback", latency_seconds=0.1, success=True)
    primary = ScriptedProvider([result("from primary")])
    fallback = ScriptedProvider([result("from fallback")])
    router, _ = _router(
        {"primary": primary, "fallback": fallback},
        order_by_health=True,
        health=health,
    )
    routed = asyncio.run(router.complete("default", REQUEST))
    assert routed.provider_name == "fallback"
    assert primary.calls == 0  # never tried: health put fallback first
