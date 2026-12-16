import asyncio

import pytest

from llm_gateway.errors import ProviderError
from tests.conftest import (
    ALPHA_KEY,
    BETA_KEY,
    DOWN,
    ScriptedProvider,
    chat,
    make_client,
    make_config,
    result,
)


def test_health_readiness_and_request_ids():
    client = make_client()
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz").json()
    assert ready["routes"] == ["default"]
    assert ready["breakers"] == {"primary": "closed", "fallback": "closed"}
    response = client.get("/healthz", headers={"X-Request-ID": "req-123"})
    assert response.headers["X-Request-ID"] == "req-123"
    assert response.headers["X-Trace-ID"]


def test_auth_required_and_unknown_key_rejected():
    client = make_client()
    assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert chat(client, key="wrong-key").status_code == 401


def test_echo_end_to_end_openai_shape():
    client = make_client()
    response = chat(client)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Demo response: hello gateway"
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}
    assert body["gateway"]["provider"] == "primary"


def test_failover_after_retries_charges_only_the_answer():
    primary = ScriptedProvider([DOWN])
    fallback = ScriptedProvider([result("from fallback")])
    client = make_client(overrides={"primary": primary, "fallback": fallback})
    response = chat(client)
    assert response.status_code == 200
    body = response.json()
    assert primary.calls == 2  # retried once, then fallback
    assert [a["outcome"] for a in body["gateway"]["attempts"]] == ["failure", "failure", "success"]
    assert body["gateway"]["provider"] == "fallback"
    # fallback pricing only: 10*0.5/1000 + 20*1.0/1000 = 0.025, charged once
    assert body["gateway"]["cost_usd"] == pytest.approx(0.025)
    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {ALPHA_KEY}"}).json()
    assert usage["spent_usd"] == pytest.approx(0.025)
    assert usage["reserved_usd"] == 0


def test_non_retryable_error_skips_retry_but_still_falls_back():
    primary = ScriptedProvider([ProviderError("HTTP 400", retryable=False)])
    client = make_client(overrides={"primary": primary, "fallback": ScriptedProvider([result()])})
    assert chat(client).status_code == 200
    assert primary.calls == 1


def test_all_providers_down_is_502_and_charges_nothing():
    client = make_client(overrides={"primary": ScriptedProvider([DOWN]),
                                    "fallback": ScriptedProvider([DOWN])})
    response = chat(client)
    assert response.status_code == 502
    assert len(response.json()["attempts"]) == 4
    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {ALPHA_KEY}"}).json()
    assert usage["spent_usd"] == 0 and usage["reserved_usd"] == 0


def test_timeout_falls_back():
    class Slow:
        async def complete(self, request):
            await asyncio.sleep(5)

    config = make_config(resilience={"max_attempts_per_provider": 1, "timeout_seconds": 0.05,
                                     "backoff_seconds": 0, "breaker_failure_threshold": 2,
                                     "breaker_reset_seconds": 30})
    client = make_client(config=config, overrides={"primary": Slow(),
                                                   "fallback": ScriptedProvider([result()])})
    body = chat(client).json()
    assert body["gateway"]["provider"] == "fallback"
    assert "timeout" in body["gateway"]["attempts"][0]["error"]


def test_circuit_breaker_opens_skips_and_recovers(clock):
    primary = ScriptedProvider([DOWN, DOWN, DOWN, DOWN, result("primary is back")])
    client = make_client(overrides={"primary": primary,
                                    "fallback": ScriptedProvider([result()])}, clock=clock)
    chat(client)   # primary fails (streak 1)
    chat(client)   # primary fails (streak 2 = threshold, breaker opens)
    assert primary.calls == 4
    body = chat(client).json()   # primary skipped entirely
    assert primary.calls == 4
    assert body["gateway"]["attempts"][0]["outcome"] == "skipped_circuit_open"
    clock.advance(31)            # reset window passes: one trial allowed
    body = chat(client).json()
    assert body["gateway"]["provider"] == "primary"
    assert body["choices"][0]["message"]["content"] == "primary is back"


def test_budget_cutoff_is_402_and_other_team_unaffected():
    config = make_config()
    data = config.model_dump()
    data["teams"][0]["budget_usd"] = 0.15   # one 0.102 hold fits, the next does not
    from llm_gateway.config import GatewayConfig
    client = make_client(config=GatewayConfig.model_validate(data),
                         overrides={"primary": ScriptedProvider([result(prompt=10, completion=40)])})
    assert chat(client).status_code == 200        # charges 0.09
    assert chat(client).status_code == 402        # 0.09 + 0.102 hold > 0.15
    assert chat(client, key=BETA_KEY).status_code == 200


def test_rate_limit_429_with_retry_after_and_refill(clock):
    config = make_config()
    data = config.model_dump()
    data["teams"][0]["rate_limit"] = {"capacity": 2, "refill_per_second": 0.5}
    from llm_gateway.config import GatewayConfig
    client = make_client(config=GatewayConfig.model_validate(data), clock=clock)
    assert chat(client).status_code == 200
    assert chat(client).status_code == 200
    limited = chat(client)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "2"
    clock.advance(2)
    assert chat(client).status_code == 200


def test_unknown_model_is_404():
    assert chat(make_client(), model="nope").status_code == 404


def test_metrics_expose_outcomes_tokens_and_cost():
    client = make_client(overrides={"primary": ScriptedProvider([DOWN]),
                                    "fallback": ScriptedProvider([result()])})
    chat(client)
    text = client.get("/metrics").text
    assert 'llm_gateway_chat_requests_total{outcome="success",team="alpha"} 1.0' in text
    assert 'llm_gateway_provider_attempts_total{outcome="failure",provider="primary"} 2.0' in text
    assert "llm_gateway_tokens_total" in text
    assert "llm_gateway_cost_usd_total" in text
    assert "llm_gateway_chat_latency_seconds_count 1.0" in text
