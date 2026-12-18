"""A tiny Prometheus text-format metrics registry.

Counters (plus a latency sum/count pair) and gauges for point-in-time
values such as provider health scores -- enough for the shipped Grafana
dashboard, with no extra dependency. Labels are escaped per the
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
    "llm_gateway_provider_health_score": "Provider health score in [0, 1] from EWMA latency and error rate",
}

_GAUGES = {"llm_gateway_provider_health_score"}


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self) -> None:
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._gauges[key] = value

    def render(self) -> str:
        with self._lock:
            items = sorted({**self._counters, **self._gauges}.items())
            gauge_names = {name for name, _ in self._gauges}
        lines: list[str] = []
        seen: set[str] = set()
        for (name, labels), value in items:
            if name not in seen:
                seen.add(name)
                if name in _DESCRIPTIONS:
                    lines.append(f"# HELP {name} {_DESCRIPTIONS[name]}")
                kind = "gauge" if name in gauge_names or name in _GAUGES else "counter"
                lines.append(f"# TYPE {name} {kind}")
            label_text = ""
            if labels:
                inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
                label_text = "{" + inner + "}"
            lines.append(f"{name}{label_text} {value}")
        return "\n".join(lines) + ("\n" if lines else "")
