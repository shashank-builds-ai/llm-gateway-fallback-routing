"""Configuration loading and validation.

Config is a JSON file (see ``config.example.json``). Team API keys appear
only as SHA-256 hashes; provider secrets are never in the file at all —
a provider names the environment variable its key is read from.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class RateLimitConfig(BaseModel):
    capacity: float = Field(gt=0)
    refill_per_second: float = Field(gt=0)


class TeamConfig(BaseModel):
    id: str = Field(min_length=1)
    api_key_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    budget_usd: float = Field(ge=0)
    rate_limit: RateLimitConfig


class ProviderConfig(BaseModel):
    name: str = Field(min_length=1)
    kind: Literal["echo", "openai", "anthropic", "ollama"]
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    input_usd_per_1k_tokens: float = Field(default=0.0, ge=0)
    output_usd_per_1k_tokens: float = Field(default=0.0, ge=0)


class ResilienceConfig(BaseModel):
    max_attempts_per_provider: int = Field(default=2, ge=1, le=5)
    timeout_seconds: float = Field(default=10.0, gt=0)
    backoff_seconds: float = Field(default=0.1, ge=0)
    breaker_failure_threshold: int = Field(default=3, ge=1)
    breaker_reset_seconds: float = Field(default=30.0, gt=0)


class GatewayConfig(BaseModel):
    teams: list[TeamConfig] = Field(min_length=1)
    providers: list[ProviderConfig] = Field(min_length=1)
    routes: dict[str, list[str]] = Field(min_length=1)
    resilience: ResilienceConfig = ResilienceConfig()

    @model_validator(mode="after")
    def _check_references(self) -> "GatewayConfig":
        team_ids = [t.id for t in self.teams]
        if len(set(team_ids)) != len(team_ids):
            raise ValueError("team ids must be unique")
        hashes = [t.api_key_sha256 for t in self.teams]
        if len(set(hashes)) != len(hashes):
            raise ValueError("team API keys must be unique")
        names = [p.name for p in self.providers]
        if len(set(names)) != len(names):
            raise ValueError("provider names must be unique")
        known = set(names)
        for alias, chain in self.routes.items():
            if not chain:
                raise ValueError(f"route {alias!r} is empty")
            missing = [n for n in chain if n not in known]
            if missing:
                raise ValueError(f"route {alias!r} names unknown providers: {missing}")
        return self


def load_config(path: str | Path) -> GatewayConfig:
    return GatewayConfig.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
