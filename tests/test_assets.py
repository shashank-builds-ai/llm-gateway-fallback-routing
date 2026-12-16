import json
import re
from pathlib import Path

from llm_gateway.config import hash_api_key, load_config
from llm_gateway.demo import run_demo
from llm_gateway.metrics import _DESCRIPTIONS

ROOT = Path(__file__).resolve().parents[1]


def test_grafana_dashboard_only_queries_metrics_the_gateway_emits():
    dashboard = json.loads((ROOT / "dashboards" / "grafana-llm-gateway.json").read_text())
    expressions = " ".join(t["expr"] for p in dashboard["panels"] for t in p["targets"])
    queried = set(re.findall(r"llm_gateway_[a-z_]+", expressions))
    assert queried
    assert queried <= set(_DESCRIPTIONS)


def test_example_config_loads_and_demo_keys_are_the_documented_fakes():
    config = load_config(ROOT / "config.example.json")
    assert config.teams[0].api_key_sha256 == hash_api_key("demo-key-alpha-not-a-secret")
    assert config.routes == {"default": ["echo-main"]}


def test_offline_demo_shows_failover_and_rate_limit():
    output = "\n".join(run_demo())
    assert "served by: fallback" in output
    assert "HTTP 429" in output
