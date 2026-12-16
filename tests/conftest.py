from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig, hash_api_key
from llm_gateway.errors import ProviderError
from llm_gateway.models import ChatRequest, ProviderResult

ALPHA_KEY = "test-key-alpha"
BETA_KEY = "test-key-beta"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedProvider:
    """Plays back a list of results/errors; the last entry repeats."""

    def __init__(self, script: list[ProviderResult | Exception]) -> None:
        self.script = script
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ProviderResult:
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def result(content: str = "ok", prompt: int = 10, completion: int = 20) -> ProviderResult:
    return ProviderResult(
        content=content, model="scripted", prompt_tokens=prompt, completion_tokens=completion
    )


def make_config(**changes) -> GatewayConfig:
    data = {
        "teams": [
            {
                "id": "alpha",
                "api_key_sha256": hash_api_key(ALPHA_KEY),
                "budget_usd": 1.00,
                "rate_limit": {"capacity": 5, "refill_per_second": 1.0},
            },
            {
                "id": "beta",
                "api_key_sha256": hash_api_key(BETA_KEY),
                "budget_usd": 1.00,
                "rate_limit": {"capacity": 5, "refill_per_second": 1.0},
            },
        ],
        "providers": [
            {"name": "primary", "kind": "echo", "model": "p",
             "input_usd_per_1k_tokens": 1.0, "output_usd_per_1k_tokens": 2.0},
            {"name": "fallback", "kind": "echo", "model": "f",
             "input_usd_per_1k_tokens": 0.5, "output_usd_per_1k_tokens": 1.0},
        ],
        "routes": {"default": ["primary", "fallback"]},
        "resilience": {
            "max_attempts_per_provider": 2,
            "backoff_seconds": 0.0,
            "timeout_seconds": 1.0,
            "breaker_failure_threshold": 2,
            "breaker_reset_seconds": 30.0,
        },
    }
    data.update(changes)
    return GatewayConfig.model_validate(data)


def make_client(config=None, overrides=None, clock=None) -> TestClient:
    return TestClient(create_app(config or make_config(), provider_overrides=overrides, clock=clock or FakeClock()))


def chat(client: TestClient, key: str = ALPHA_KEY, **body):
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": "hello gateway"}],
        "max_tokens": 50,
    }
    payload.update(body)
    return client.post(
        "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {key}"}
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


DOWN = ProviderError("down", retryable=True)
