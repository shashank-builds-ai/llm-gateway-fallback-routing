"""A tiny Prometheus text-format counter registry.

Only counters (plus a latency sum/count pair) — enough for the shipped
Grafana dashboard, with no extra dependency. Labels are escaped per the
Prometheus exposition format.
"""

from __future__ import annotations

import threading

_DESCRIPTIONS = {
    "llm_gateway_chat_requests_total": "Chat requests by team and outcome",
    "llm_gateway_provider_attempts_total": "Provider call attempts by provider and outcome",
    "llm_gateway_provider_skipped_total": "Providers skipped because their circuit breaker was open",
    "llm_gateway_tokens_total": "Tokens billed by team, provider, and direction",
    "llm_gateway_cost_usd_total": "USD charged to team budgets by team and provider",
    "llm_gateway_chat_latency_seconds_sum": "Total chat request latency in seconds",
    "llm_gateway_chat_latency_seconds_count": "Chat requests timed",
}


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self) -> None:
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def render(self) -> str:
        with self._lock:
            items = sorted(self._counters.items())
        lines: list[str] = []
        seen: set[str] = set()
        for (name, labels), value in items:
            if name not in seen:
                seen.add(name)
                if name in _DESCRIPTIONS:
                    lines.append(f"# HELP {name} {_DESCRIPTIONS[name]}")
                lines.append(f"# TYPE {name} counter")
            label_text = ""
            if labels:
                inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
                label_text = "{" + inner + "}"
            lines.append(f"{name}{label_text} {value}")
        return "\n".join(lines) + ("\n" if lines else "")
