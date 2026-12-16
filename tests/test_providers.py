"""Adapter tests against httpx mock transports. No network, no real keys."""

import asyncio
import json

import httpx
import pytest

from llm_gateway.config import ProviderConfig
from llm_gateway.errors import ProviderError
from llm_gateway.models import ChatRequest
from llm_gateway.providers import build_provider
from llm_gateway.providers.echo import EchoProvider
from llm_gateway.providers.http_providers import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIProvider,
)

REQUEST = ChatRequest(
    messages=[
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Name a primary colour"},
    ],
    max_tokens=16,
)


def client_returning(payload, status=200, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen["url"] = str(request.url)
            seen["headers"] = dict(request.headers)
            seen["json"] = json.loads(request.content)
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_echo_is_deterministic_and_respects_max_tokens():
    provider = EchoProvider()
    first = asyncio.run(provider.complete(REQUEST))
    assert first == asyncio.run(provider.complete(REQUEST))
    assert first.content == "Demo response: Name a primary colour"
    short = ChatRequest(messages=[{"role": "user", "content": "one two three four"}], max_tokens=3)
    assert asyncio.run(provider.complete(short)).completion_tokens == 3


def test_openai_adapter_request_and_response():
    seen = {}
    provider = OpenAIProvider(
        model="m-test", base_url="https://example.invalid/v1", api_key="fake-test-key",
        client=client_returning({
            "model": "m-test",
            "choices": [{"message": {"content": "Blue"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 1},
        }, seen=seen),
    )
    out = asyncio.run(provider.complete(REQUEST))
    assert (out.content, out.prompt_tokens, out.completion_tokens) == ("Blue", 11, 1)
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["headers"]["authorization"] == "Bearer fake-test-key"
    assert seen["json"]["model"] == "m-test" and seen["json"]["max_tokens"] == 16


def test_anthropic_adapter_splits_system_and_joins_text():
    seen = {}
    provider = AnthropicProvider(
        model="c-test", base_url="https://example.invalid", api_key="fake-test-key",
        client=client_returning({
            "model": "c-test",
            "content": [{"type": "text", "text": "Bl"}, {"type": "text", "text": "ue"}],
            "usage": {"input_tokens": 12, "output_tokens": 2},
            "stop_reason": "end_turn",
        }, seen=seen),
    )
    out = asyncio.run(provider.complete(REQUEST))
    assert out.content == "Blue" and out.prompt_tokens == 12
    assert seen["json"]["system"] == "Be terse."
    assert [m["role"] for m in seen["json"]["messages"]] == ["user"]
    assert seen["headers"]["x-api-key"] == "fake-test-key"


def test_ollama_adapter_uses_reported_counts():
    seen = {}
    provider = OllamaProvider(
        model="local-test", base_url="http://localhost:9",
        client=client_returning({
            "model": "local-test", "message": {"content": "Blue"},
            "prompt_eval_count": 9, "eval_count": 1, "done_reason": "stop",
        }, seen=seen),
    )
    out = asyncio.run(provider.complete(REQUEST))
    assert (out.content, out.prompt_tokens) == ("Blue", 9)
    assert seen["json"]["stream"] is False
    assert seen["json"]["options"]["num_predict"] == 16


@pytest.mark.parametrize("status,retryable", [(429, True), (503, True), (400, False), (401, False)])
def test_http_status_maps_to_retryable_without_leaking_body(status, retryable):
    provider = OpenAIProvider(
        model="m", base_url="https://example.invalid", api_key="fake",
        client=client_returning({"error": "upstream detail that must not leak"}, status=status),
    )
    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.complete(REQUEST))
    assert caught.value.retryable is retryable
    assert "must not leak" not in str(caught.value)


def test_malformed_response_is_a_provider_error():
    provider = OpenAIProvider(model="m", base_url="https://example.invalid", api_key="fake",
                              client=client_returning({"choices": []}))
    with pytest.raises(ProviderError, match="malformed"):
        asyncio.run(provider.complete(REQUEST))


def test_factory_reads_key_from_environment_only(monkeypatch):
    config = ProviderConfig(name="oa", kind="openai", model="m", api_key_env="GATEWAY_TEST_KEY")
    monkeypatch.delenv("GATEWAY_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="GATEWAY_TEST_KEY"):
        build_provider(config)
    monkeypatch.setenv("GATEWAY_TEST_KEY", "fake-test-key")
    assert isinstance(build_provider(config, client=client_returning({})), OpenAIProvider)
