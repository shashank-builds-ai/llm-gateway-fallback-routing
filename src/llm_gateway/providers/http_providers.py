"""OpenAI, Anthropic, and Ollama adapters over httpx.

Keys come from the environment (wired up in ``providers/__init__.py``),
never from config files. The httpx client is injectable so tests run
against a mock transport — no network, no real keys. Error messages
carry the HTTP status only, never the upstream body, so vendor error
payloads cannot leak into gateway logs or responses.
"""

from __future__ import annotations

from typing import Any

import httpx

from llm_gateway.errors import ProviderError
from llm_gateway.models import ChatRequest, ProviderResult


class _HttpProvider:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = client or httpx.AsyncClient()

    async def _post(self, path: str, payload: dict[str, Any], headers: dict[str, str]) -> Any:
        try:
            response = await self._client.post(
                f"{self.base_url}{path}", json=payload, headers=headers
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{type(self).__name__} timed out", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{type(self).__name__} transport error", retryable=True) from exc
        if response.status_code >= 400:
            retryable = response.status_code == 429 or response.status_code >= 500
            raise ProviderError(
                f"{type(self).__name__} returned HTTP {response.status_code}",
                retryable=retryable,
            )
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(f"{type(self).__name__} returned invalid JSON", retryable=False) from exc

    @staticmethod
    def _require(condition: bool, what: str) -> None:
        if not condition:
            raise ProviderError(f"malformed provider response: missing {what}", retryable=False)


class OpenAIProvider(_HttpProvider):
    async def complete(self, request: ChatRequest) -> ProviderResult:
        data = await self._post(
            "/chat/completions",
            {
                "model": self.model,
                "messages": [m.model_dump() for m in request.messages],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            },
            {"Authorization": f"Bearer {self._api_key}"},
        )
        choices = data.get("choices") or []
        self._require(bool(choices), "choices")
        usage = data.get("usage") or {}
        return ProviderResult(
            content=choices[0]["message"]["content"],
            model=data.get("model", self.model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choices[0].get("finish_reason") or "stop",
        )


class AnthropicProvider(_HttpProvider):
    async def complete(self, request: ChatRequest) -> ProviderResult:
        system = "\n".join(m.content for m in request.messages if m.role == "system")
        turns = [m.model_dump() for m in request.messages if m.role != "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            payload["system"] = system
        data = await self._post(
            "/v1/messages",
            payload,
            {"x-api-key": self._api_key or "", "anthropic-version": "2023-06-01"},
        )
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        self._require(bool(text), "text content")
        usage = data.get("usage") or {}
        return ProviderResult(
            content=text,
            model=data.get("model", self.model),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            finish_reason=data.get("stop_reason") or "stop",
        )


class OllamaProvider(_HttpProvider):
    async def complete(self, request: ChatRequest) -> ProviderResult:
        data = await self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": [m.model_dump() for m in request.messages],
                "stream": False,
                "options": {
                    "num_predict": request.max_tokens,
                    "temperature": request.temperature,
                },
            },
            {},
        )
        message = data.get("message") or {}
        self._require("content" in message, "message content")
        content = message["content"]
        return ProviderResult(
            content=content,
            model=data.get("model", self.model),
            prompt_tokens=int(data.get("prompt_eval_count", request.estimated_prompt_tokens())),
            completion_tokens=int(data.get("eval_count", len(content.split()))),
            finish_reason=data.get("done_reason") or "stop",
        )
