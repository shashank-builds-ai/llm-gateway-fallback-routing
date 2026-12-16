"""Request models and the provider result type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """The subset of the OpenAI chat shape this gateway supports."""

    model: str = "default"
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    def estimated_prompt_tokens(self) -> int:
        """A deliberately crude whitespace count, used only for reserving budget.

        Real charging always uses the token usage the provider reports.
        Whitespace counting can undercount dense text (code, JSON), so a
        reservation is an estimate, not a hard cap on a single request.
        """
        return sum(len(m.content.split()) for m in self.messages)


@dataclass(frozen=True)
class ProviderResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"
