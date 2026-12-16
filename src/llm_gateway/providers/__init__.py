"""Provider factory: config in, adapter out. Keys from the environment only."""

from __future__ import annotations

import os

import httpx

from llm_gateway.config import ProviderConfig
from llm_gateway.providers.base import Provider
from llm_gateway.providers.echo import EchoProvider
from llm_gateway.providers.http_providers import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIProvider,
)

_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "ollama": "http://localhost:11434",
}
_HTTP_KINDS = {"openai": OpenAIProvider, "anthropic": AnthropicProvider, "ollama": OllamaProvider}


def build_provider(config: ProviderConfig, client: httpx.AsyncClient | None = None) -> Provider:
    if config.kind == "echo":
        return EchoProvider(model=config.model)
    api_key = None
    if config.api_key_env:
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"provider {config.name!r} needs environment variable "
                f"{config.api_key_env} to be set"
            )
    elif config.kind in ("openai", "anthropic"):
        raise ValueError(f"provider {config.name!r} must name api_key_env")
    cls = _HTTP_KINDS[config.kind]
    return cls(
        model=config.model,
        base_url=config.base_url or _DEFAULT_BASE_URLS[config.kind],
        api_key=api_key,
        client=client,
    )


__all__ = ["Provider", "EchoProvider", "build_provider"]
