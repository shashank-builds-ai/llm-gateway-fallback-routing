"""A deterministic offline provider for demos and tests.

It is not a language model: it answers with a labelled echo of the last
user message and counts whitespace-separated words as tokens. That is
enough to exercise routing, budgets, and metrics with no API key and no
network, and it never pretends to be more.
"""

from __future__ import annotations

from llm_gateway.models import ChatRequest, ProviderResult


class EchoProvider:
    def __init__(self, model: str = "echo-demo") -> None:
        self.model = model

    async def complete(self, request: ChatRequest) -> ProviderResult:
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            request.messages[-1].content,
        )
        words = f"Demo response: {last_user}".split()[: request.max_tokens]
        content = " ".join(words)
        return ProviderResult(
            content=content,
            model=self.model,
            prompt_tokens=request.estimated_prompt_tokens(),
            completion_tokens=len(words),
        )
