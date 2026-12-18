import math
from decimal import Decimal

import pytest

from llm_gateway.budget import BudgetLedger, token_cost
from llm_gateway.circuit_breaker import BreakerState, CircuitBreaker
from llm_gateway.config import GatewayConfig, hash_api_key
from llm_gateway.errors import BudgetExceeded
from llm_gateway.metrics import Metrics
from llm_gateway.rate_limit import TokenBucket
from tests.conftest import FakeClock


def test_token_bucket_refills_and_reports_wait(clock):
    bucket = TokenBucket(capacity=2, refill_per_second=0.5, clock=clock)
    assert bucket.try_acquire() == (True, 0.0)
    assert bucket.try_acquire() == (True, 0.0)
    allowed, wait = bucket.try_acquire()
    assert not allowed and wait == pytest.approx(2.0)
    clock.advance(2.0)
    assert bucket.try_acquire()[0]
    clock.advance(100)  # never refills past capacity
    assert bucket.available == 2
    # Non-finite limits/costs would corrupt the bucket (NaN comparisons
    # are always False, so a NaN cost would silently drain or pass).
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            TokenBucket(capacity=bad, refill_per_second=1.0, clock=clock)
        with pytest.raises(ValueError, match="finite"):
            TokenBucket(capacity=1.0, refill_per_second=bad, clock=clock)
        with pytest.raises(ValueError, match="finite"):
            bucket.try_acquire(cost=bad)
    with pytest.raises(ValueError, match="positive"):
        bucket.try_acquire(cost=0)
    with pytest.raises(ValueError, match="positive"):
        bucket.try_acquire(cost=-1)
    assert bucket.available == 2  # rejected costs took nothing


def test_circuit_breaker_full_cycle(clock):
    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=30, clock=clock)
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert not breaker.allow_request()
    clock.advance(29)
    assert not breaker.allow_request()
    clock.advance(1)
    assert breaker.allow_request()          # the single half-open trial
    assert not breaker.allow_request()      # everyone else waits
    breaker.record_failure()                # trial failed: reopen
    assert breaker.state is BreakerState.OPEN
    clock.advance(30)
    assert breaker.allow_request()
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.allow_request()


def test_success_resets_failure_streak(clock):
    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=30, clock=clock)
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED


def test_budget_reservation_blocks_concurrent_overspend():
    ledger = BudgetLedger({"alpha": 1.00})
    first = ledger.reserve("alpha", Decimal("0.80"))
    with pytest.raises(BudgetExceeded):
        ledger.reserve("alpha", Decimal("0.30"))
    ledger.commit(first, Decimal("0.50"))   # actual below the hold
    ledger.reserve("alpha", Decimal("0.30"))
    snap = ledger.snapshot("alpha")
    assert snap["spent_usd"] == 0.50 and snap["reserved_usd"] == 0.30
    assert snap["remaining_usd"] == pytest.approx(0.20)


def test_reservation_settles_exactly_once():
    ledger = BudgetLedger({"alpha": 1.00})
    reservation = ledger.reserve("alpha", Decimal("0.10"))
    ledger.commit(reservation, Decimal("0.10"))
    with pytest.raises(ValueError):
        ledger.commit(reservation, Decimal("0.10"))
    with pytest.raises(ValueError):
        ledger.release(reservation)
    assert ledger.snapshot("alpha")["spent_usd"] == 0.10


def test_release_frees_the_hold():
    ledger = BudgetLedger({"alpha": 0.10})
    ledger.release(ledger.reserve("alpha", Decimal("0.10")))
    ledger.reserve("alpha", Decimal("0.10"))  # fits again


def test_token_cost_is_exact_decimal():
    assert token_cost(1500, 500, 0.10, 0.30) == Decimal("0.300")


def test_metrics_render_escapes_labels():
    metrics = Metrics()
    metrics.inc("llm_gateway_chat_requests_total", team='a"b', outcome="success")
    text = metrics.render()
    assert '# TYPE llm_gateway_chat_requests_total counter' in text
    assert 'team="a\\"b"' in text


def test_config_rejects_unknown_provider_in_route():
    with pytest.raises(ValueError, match="unknown providers"):
        GatewayConfig.model_validate({
            "teams": [{"id": "a", "api_key_sha256": hash_api_key("k"), "budget_usd": 1,
                       "rate_limit": {"capacity": 1, "refill_per_second": 1}}],
            "providers": [{"name": "echo", "kind": "echo", "model": "e"}],
            "routes": {"default": ["nope"]},
        })


def test_config_rejects_plaintext_looking_key():
    with pytest.raises(ValueError):
        GatewayConfig.model_validate({
            "teams": [{"id": "a", "api_key_sha256": "not-a-hash", "budget_usd": 1,
                       "rate_limit": {"capacity": 1, "refill_per_second": 1}}],
            "providers": [{"name": "echo", "kind": "echo", "model": "e"}],
            "routes": {"default": ["echo"]},
        })
