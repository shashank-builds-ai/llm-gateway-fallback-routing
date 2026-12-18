# LLM Gateway with Fallback Routing

A shared HTTP service for model requests, centralising team budgets,
request limits, and provider failover instead of duplicating that logic
in each client. Built from scratch in Python (FastAPI + httpx); the token
bucket, circuit breaker, budget ledger, router, and metrics exporter
are original code in `src/llm_gateway/`, with no other runtime
dependencies.

It runs end to end offline: a deterministic echo provider stands in for
a model, so the demo and the full test suite need no API keys and no
network. OpenAI, Anthropic, and Ollama adapters are included and tested
against mocked HTTP transport; they have not been exercised against the
live vendor APIs in this repo.

## What works

| Area | Behaviour |
|---|---|
| API | `POST /v1/chat/completions` (OpenAI-style subset), `GET /v1/usage`, `/healthz`, `/readyz`, `/metrics` |
| Auth | Bearer API key per team; config stores only the SHA-256 hash, compared with `hmac.compare_digest` |
| Rate limiting | In-memory token bucket per team (capacity + refill/second); `429` with `Retry-After` |
| Budgets | Per-team USD limit. Each request reserves an estimated cost first, then settles once at the actual cost of the provider-reported token usage. `402` when spent + reserved + estimate exceeds the limit |
| Routing | Model alias → ordered provider chain. Retryable errors retry the same provider with backoff; any provider error then falls back to the next. Hard timeout per attempt |
| Provider health | EWMA latency + error-rate score in [0, 1] per provider, shrunk toward a neutral prior until evidence accrues; exposed on `/readyz` and as the `llm_gateway_provider_health_score` gauge, and usable to order a route healthiest-first |
| Circuit breaker | Per provider: opens after N consecutive failed requests, skips the provider during the reset window, then allows one half-open trial |
| Providers | `echo` (offline demo), `openai`, `anthropic`, `ollama`. Vendor keys are read from the environment only |
| Observability | Prometheus text `/metrics`, JSON request logs with request/trace IDs (also returned as headers), an original Grafana dashboard in `dashboards/` |

Defaults are in-memory and single-process (see Limitations). There is
no Redis, OpenTelemetry, streaming, or database in this repo — those
were left out rather than shipped as untested stubs.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|Bearer key| A[FastAPI app]
    A --> AU[Auth: hashed team keys]
    AU --> RL[Token bucket per team]
    RL --> B[Budget reservation]
    B --> R[Router: ordered chain]
    R --> CB1{Circuit breaker}
    CB1 --> P1[Primary provider]
    R -->|on failure| CB2{Circuit breaker}
    CB2 --> P2[Fallback provider]
    P1 --> S[Settle reservation once<br/>at actual token cost]
    P2 --> S
    S --> M[Metrics + JSON logs]
    S --> C
```

A request that fails everywhere releases its reservation and returns
`502` with the attempt list, so a team is only ever charged for an
answer it received — retries and fallbacks happen inside one
reservation and cannot double-charge.

## Provider health scoring

The circuit breaker is binary; health scoring is the graded version.
Every attempt folds its latency and outcome into per-provider EWMA
averages (`llm_gateway.health.HealthTracker`, `alpha=0.2` by default),
blended into a score in [0, 1] where errors dominate latency
(`error_weight=0.7`, latency measured against a 2s budget) and shrunk
toward a neutral 0.5 prior until enough samples accumulate — one fast
success does not crown a provider, and an unseen provider is neither
preferred nor avoided. Scores appear on `/readyz` under `health` and on
`/metrics` as the `llm_gateway_provider_health_score` gauge.

Routing keeps the configured order by default. Opt in to
healthiest-first ordering per router (ties keep the configured order):

```python
from llm_gateway.health import HealthTracker
from llm_gateway.routing import Router

router = Router(bindings, routes, resilience, metrics,
                health=HealthTracker(alpha=0.3), order_by_health=True)
router.provider_health()        # {name: ProviderHealth(...)}
router.health_ranking("default")  # provider names, healthiest first
```

## Quickstart (offline, no keys)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m llm_gateway.demo
```

Verified output of the demo (the primary is a scripted outage; keys and
prices are invented demo numbers):

```text
1) failover request -> HTTP 200
   attempts: [{"provider": "primary", "outcome": "failure", "error": "scripted demo outage"}, {"provider": "primary", "outcome": "failure", "error": "scripted demo outage"}, {"provider": "fallback", "outcome": "success"}]
   served by: fallback
   content: Demo response: Explain fallback routing briefly
   usage: {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}  cost_usd: 0.0022
2) second request -> HTTP 200
3) third request (bucket capacity 2) -> HTTP 429, Retry-After: 10s
4) usage: {"team": "alpha", "budget_usd": 1.0, "spent_usd": 0.0044, "reserved_usd": 0.0, "remaining_usd": 0.9956}
5) selected metrics:
   llm_gateway_chat_requests_total{outcome="rate_limited",team="alpha"} 1.0
   llm_gateway_chat_requests_total{outcome="success",team="alpha"} 2.0
   llm_gateway_cost_usd_total{provider="fallback",team="alpha"} 0.0044
```

Test suite at the time of writing: **43 passed** (`pytest`, Python
3.12), covering failover, no double-charge, budget cutoff, 429 +
refill, the full circuit-breaker cycle, provider health scoring and health-ordered routing, timeouts, auth, metrics, the
three HTTP adapters with mocked transport, and a check that the Grafana
dashboard only queries metrics the gateway actually emits.

## Running the server

```bash
GATEWAY_CONFIG=config.example.json uvicorn llm_gateway.app:create_app --factory --port 8000
```

`config.example.json` defines two teams (fake demo keys
`demo-key-alpha-not-a-secret` / `demo-key-beta-not-a-secret`, stored as
hashes) and the echo provider. Verified request and response (IDs and
timestamps vary):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer demo-key-alpha-not-a-secret" \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"hello gateway"}],"max_tokens":32}'
```

```json
{"id":"chatcmpl-...","object":"chat.completion","model":"echo-demo",
 "choices":[{"index":0,"message":{"role":"assistant","content":"Demo response: hello gateway"},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6},
 "gateway":{"provider":"echo-main","attempts":[{"provider":"echo-main","outcome":"success"}],"cost_usd":0.0014,"request_id":"...","trace_id":"..."}}
```

`GET /v1/usage` with the same key then reports
`{"team":"alpha","budget_usd":25.0,"spent_usd":0.0014,"reserved_usd":0.0,"remaining_usd":24.9986}`.

A `Dockerfile` is included (non-root, healthcheck, example config by
default); mount your own config and set `GATEWAY_CONFIG` for real use.

## Real providers

Add providers to your config and export the keys they name. Prices are
yours to set per 1k tokens — the repo ships no vendor pricing claims:

```json
{"name": "oa", "kind": "openai", "model": "<model>", "api_key_env": "OPENAI_API_KEY",
 "input_usd_per_1k_tokens": 0.0, "output_usd_per_1k_tokens": 0.0}
{"name": "an", "kind": "anthropic", "model": "<model>", "api_key_env": "ANTHROPIC_API_KEY",
 "input_usd_per_1k_tokens": 0.0, "output_usd_per_1k_tokens": 0.0}
{"name": "local", "kind": "ollama", "model": "<model>", "base_url": "http://localhost:11434"}
```

Then route an alias through them, e.g. `"routes": {"default": ["oa", "an", "local"]}`.
See `.env.example`. Team key hashes:
`python3 -c "from llm_gateway.config import hash_api_key; print(hash_api_key('your-key'))"`.

## Design decisions and trade-offs

- **Reserve, then settle.** Checking "spent < limit" before a call lets
  concurrent requests all pass against the same remaining budget. A
  reservation holds the estimate up front and settles exactly once
  (a second settle raises), which is also what makes retries safe.
- **The hold is the priciest provider's estimate** for the route, at
  full `max_tokens`, so fallback never changes what was held. Cost: a
  nearly-exhausted budget can reject a request a cheaper provider
  could have served.
- **Prompt tokens are estimated by whitespace** for the hold only;
  charging always uses provider-reported usage. Dense text (code, JSON)
  can make the actual charge exceed the hold, so a budget is a strong
  guardrail, not a hard cap on one request.
- **Money is `Decimal`**, converted from config via `str`, so ledger
  arithmetic does not accumulate float error.
- **One breaker failure per provider per request**, however many
  retries ran — otherwise a retry setting would silently change the
  breaker threshold.
- **Non-retryable errors still fall back.** A 400 from one vendor does
  not predict the next vendor; only same-provider retries are skipped.
- **Upstream error bodies are dropped.** Errors carry the HTTP status
  only, so vendor payloads cannot leak into logs or client responses.
- **Hand-rolled metrics** (counters + latency sum/count) instead of a
  client library: enough for the shipped dashboard, one less dependency.
  The cost is no histograms/quantiles — only mean latency.

## Failure handling

| Failure | Result |
|---|---|
| Unknown / missing key | `401` |
| Unknown model alias | `404`, before any limit is consumed |
| Bucket empty | `429` + `Retry-After` |
| Budget cannot cover the hold | `402` |
| Provider 429/5xx, timeout, transport error | Retry with backoff, then fallback |
| Provider 4xx or malformed body | No same-provider retry, fallback |
| Breaker open | Provider skipped, recorded in attempts and metrics |
| Every provider failed/skipped | `502` with attempts; reservation released, nothing charged |
| Missing vendor key env var | Startup error naming the variable |

## Limitations

- **Single process, in-memory state.** Budgets, buckets, breakers, and
  metrics reset on restart and are not shared across replicas. Scaling
  out needs a shared store behind the same interfaces
  (`BudgetLedger`, `TokenBucket`, `CircuitBreaker`) — not implemented.
- No streaming responses, no tool calls, no embeddings; chat subset only.
- Budgets are lifetime-of-process limits, not monthly windows.
- HTTP adapters are tested with mocked transport only; live vendor
  behaviour (rate-limit headers, new fields) is unverified here.
- No request/response body logging (deliberate), so debugging a bad
  prompt means reproducing it client-side.
- Config is a file read at startup; changing teams or routes is a restart.

## Extending

- **New provider:** implement `async complete(request) -> ProviderResult`
  (see `providers/base.py`), raise `ProviderError` with the right
  `retryable` flag, register the kind in `providers/__init__.py`, and add
  a mock-transport test like those in `tests/test_providers.py`.
- **Shared state:** reimplement the ledger/bucket/breaker interfaces
  against your store and inject them in `create_app`; the router and API
  do not care where state lives.
- **Monthly budgets:** key the ledger by `(team, period)` and roll the
  period in `snapshot`/`reserve`.

## Layout

```text
src/llm_gateway/   app, config, routing, budget, rate_limit,
                   circuit_breaker, metrics, models, errors, demo
src/llm_gateway/providers/   base, echo, http_providers (OpenAI/Anthropic/Ollama)
tests/             components, API behaviour, adapters, repo assets
dashboards/        Grafana dashboard JSON for the /metrics output
```

## License

MIT — see `LICENSE`.
