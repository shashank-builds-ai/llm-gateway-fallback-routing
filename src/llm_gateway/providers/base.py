"""The provider interface every adapter implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from llm_gateway.models import ChatRequest, ProviderResult


@runtime_checkable
class Provider(Protocol):
    async def complete(self, request: ChatRequest) -> ProviderResult:
        """Return a completion, or raise ``ProviderError``."""
        ...
