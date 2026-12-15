"""Monitoring stack config (Course 8): dashboards, alert rules and runbooks point at things that exist."""
import json
import re
from pathlib import Path

import pytest
from prometheus_client import REGISTRY

from compas_fairness import drift, monitoring, prediction_log  # noqa: F401  (registers the metrics)

ROOT = Path(__file__).resolve().parents[1]
PROM_DIR = ROOT / "monitoring" / "prometheus"
DASHBOARD = ROOT / "monitoring" / "grafana" / "dashboards" / "compas-monitoring.json"
RUNBOOKS = ROOT / "docs" / "runbooks.md"
PROMQL_FUNCTIONS = {"histogram_quantile", "clamp_min"}
PROMETHEUS_BUILTINS = {"up", "ALERTS"}         # series created by Prometheus itself
SEVERITIES = {"critical", "warning", "info"}


def _exposed_names() -> set[str]:
    """Every series name the API can expose (counters get _total, histograms _bucket/_sum/_count)."""
    names = set()
    for family in REGISTRY.collect():
        names.add(family.name)
        if family.type == "counter":
            names.add(family.name + "_total")
        if family.type == "histogram":
            names |= {family.name + s for s in ("_bucket", "_sum", "_count")}
    return names


def _metrics_in(expr: str) -> set[str]:
    """Metric names used in a PromQL expression (label values and functions removed)."""
    without_strings = re.sub(r'"[^"]*"', "", expr)
    tokens = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", without_strings))
    return {t for t in tokens if ("_" in t and t.islower() and t not in PROMQL_FUNCTIONS)
            or t in PROMETHEUS_BUILTINS}


def _check_expr(expr: str, exposed: set[str]) -> None:
    metrics = _metrics_in(expr)
    assert metrics, f"no metric found in {expr!r}"
    unknown = metrics - exposed - PROMETHEUS_BUILTINS
    assert not unknown, f"{expr!r} uses unknown metric(s) {unknown}"


def _yaml(path: Path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _rules() -> list[dict]:
    return [r for g in _yaml(PROM_DIR / "alerts.yml")["groups"] for r in g["rules"]]


# ---------- Grafana ----------
def test_dashboard_is_valid_and_has_all_rows():
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    rows = [p["title"] for p in dash["panels"] if p["type"] == "row"]
    for word in ("alerts", "Service", "Model", "Drift", "fairness"):
        assert any(word in r for r in rows), f"no {word} row"
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))


def test_every_dashboard_query_uses_an_existing_metric():
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    exposed = _exposed_names()
    for p in dash["panels"]:
        for t in p.get("targets", []):
            _check_expr(t["expr"], exposed)


# ---------- Prometheus ----------
def test_prometheus_scrapes_the_api_and_loads_the_rules():
    prom = _yaml(PROM_DIR / "prometheus.yml")
    compose = _yaml(ROOT / "docker-compose.yml")
    targets = [t for job in prom["scrape_configs"] for sc in job["static_configs"] for t in sc["targets"]]
    assert "api:8000" in targets
    assert "alerts.yml" in prom["rule_files"]
    assert {"api", "prometheus", "grafana"} <= set(compose["services"])


def test_alert_rules_are_complete():
    rules = _rules()
    names = [r["alert"] for r in rules]
    assert len(names) == len(set(names)), "duplicate alert names"
    for r in rules:
        assert r.get("for"), f"{r['alert']}: no 'for:' (would fire on one noisy reading)"
        assert r["labels"]["severity"] in SEVERITIES, r["alert"]
        assert r["annotations"]["summary"], r["alert"]


def test_alert_rules_use_existing_metrics():
    exposed = _exposed_names()
    for r in _rules():
        _check_expr(r["expr"], exposed)


def test_every_alert_has_a_runbook_section():
    sections = {h.lower() for h in re.findall(r"^## (\S+)", RUNBOOKS.read_text(encoding="utf-8"), re.M)}
    for r in _rules():
        url = r["annotations"]["runbook_url"]
        assert url.endswith("docs/runbooks.md#" + r["alert"].lower()), url
        assert r["alert"].lower() in sections, f"no runbook section for {r['alert']}"


def test_key_alerts_exist():
    names = {r["alert"] for r in _rules()}
    assert {"FairnessGateBreached", "InputDriftAct", "OutputDrift", "HighErrorRate", "ApiDown"} <= names
    gate = next(r for r in _rules() if r["alert"] == "FairnessGateBreached")
    assert gate["labels"]["severity"] == "critical"
    assert "0.10" in gate["expr"] and "labelled_window_size" in gate["expr"]
