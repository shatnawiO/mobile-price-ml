"""A renamed metric breaks dashboards and alerts silently. These tests make it loud."""

import json
import re
from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from prometheus_client import generate_latest

import price_agent.metrics  # noqa: F401  (registers the metrics)
from mobile_price.api import create_app

ROOT = Path(__file__).resolve().parents[1]
NAMES = re.compile(r"\b((?:agent|llm|mobile_price)_[a-z_]+)\b")


def exported() -> set:
    with TestClient(create_app()) as client:
        text = generate_latest().decode() + client.get("/metrics").text
    families = dict(re.findall(r"^# TYPE (\S+) (\S+)", text, re.MULTILINE))
    histograms = {f + s for f, kind in families.items() if kind == "histogram" for s in ("_bucket", "_count", "_sum")}
    return set(families) | histograms


def test_dashboard_and_alerts_use_only_exported_metrics():
    dashboard = json.loads((ROOT / "monitoring" / "dashboard.json").read_text(encoding="utf-8"))
    rules = yaml.safe_load((ROOT / "monitoring" / "slo-rules.yaml").read_text(encoding="utf-8"))
    queries = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]
    queries += [r["expr"] for g in rules["spec"]["groups"] for r in g["rules"]]
    used = {name for q in queries for name in NAMES.findall(re.sub(r"\{[^}]*\}|by \([^)]*\)", "", q))}
    assert len(used) >= 10
    assert used <= exported()


def test_evaluation_uses_the_model_that_the_cluster_serves():
    config = yaml.safe_load((ROOT / "k8s" / "llm" / "kustomization.yaml").read_text(encoding="utf-8"))
    literals = dict(item.split("=", 1) for item in config["configMapGenerator"][0]["literals"])
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert workflow["jobs"]["agent-eval"]["env"]["LLM_MODEL"] == literals["LLM_MODEL"]
