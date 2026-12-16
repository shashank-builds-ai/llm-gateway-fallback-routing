"""Offline end-to-end demo: failover, budget accounting, and a 429.

The primary provider here is a scripted stand-in that always fails, so
the fallback path is visible without any API key or network. Keys and
prices are invented for the demo and labelled as such. Run it with
``python -m llm_gateway.demo``.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig, hash_api_key
from llm_gateway.errors import ProviderError
from llm_gateway.models import ChatRequest, ProviderResult

DEMO_KEY = "demo-key-alpha-not-a-secret"


class _AlwaysDown:
    async def complete(self, request: ChatRequest) -> ProviderResult:
        raise ProviderError("scripted demo outage", retryable=True)


def demo_config() -> GatewayConfig:
    return GatewayConfig.model_validate(
        {
            "teams": [
                {
                    "id": "alpha",
                    "api_key_sha256": hash_api_key(DEMO_KEY),
                    "budget_usd": 1.00,
                    "rate_limit": {"capacity": 2, "refill_per_second": 0.1},
                }
            ],
            "providers": [
                {
                    "name": "primary",
                    "kind": "echo",
                    "model": "primary-demo",
                    "input_usd_per_1k_tokens": 0.50,
                    "output_usd_per_1k_tokens": 1.50,
                },
                {
                    "name": "fallback",
                    "kind": "echo",
                    "model": "echo-demo",
                    "input_usd_per_1k_tokens": 0.10,
                    "output_usd_per_1k_tokens": 0.30,
                },
            ],
            "routes": {"default": ["primary", "fallback"]},
            "resilience": {"max_attempts_per_provider": 2, "backoff_seconds": 0.0},
        }
    )


def run_demo() -> list[str]:
    app = create_app(demo_config(), provider_overrides={"primary": _AlwaysDown()})
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {DEMO_KEY}"}
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": "Explain fallback routing briefly"}],
        "max_tokens": 32,
    }
    lines: list[str] = []

    first = client.post("/v1/chat/completions", json=payload, headers=headers)
    body = first.json()
    lines.append(f"1) failover request -> HTTP {first.status_code}")
    lines.append(f"   attempts: {json.dumps(body['gateway']['attempts'])}")
    lines.append(f"   served by: {body['gateway']['provider']}")
    lines.append(f"   content: {body['choices'][0]['message']['content']}")
    lines.append(f"   usage: {json.dumps(body['usage'])}  cost_usd: {body['gateway']['cost_usd']}")

    second = client.post("/v1/chat/completions", json=payload, headers=headers)
    lines.append(f"2) second request -> HTTP {second.status_code}")

    third = client.post("/v1/chat/completions", json=payload, headers=headers)
    lines.append(
        f"3) third request (bucket capacity 2) -> HTTP {third.status_code}, "
        f"Retry-After: {third.headers.get('Retry-After')}s"
    )

    usage = client.get("/v1/usage", headers=headers).json()
    lines.append(f"4) usage: {json.dumps(usage)}")

    metric_lines = [
        line
        for line in client.get("/metrics").text.splitlines()
        if line.startswith("llm_gateway_chat_requests_total")
        or line.startswith("llm_gateway_cost_usd_total")
    ]
    lines.append("5) selected metrics:")
    lines.extend(f"   {line}" for line in metric_lines)
    return lines


def main() -> None:
    print("\n".join(run_demo()))


if __name__ == "__main__":
    main()
