"""Monitoring stack config (Course 8): Grafana and Prometheus point at metrics that really exist."""
import json
import re
from pathlib import Path

import pytest
from prometheus_client import REGISTRY

from compas_fairness import drift, monitoring, prediction_log  # noqa: F401  (registers the metrics)

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "monitoring" / "grafana" / "dashboards" / "compas-monitoring.json"
PROMQL_FUNCTIONS = {"histogram_quantile", "clamp_min"}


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


def _queries() -> list[str]:
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    return [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]


def test_dashboard_is_valid_and_has_the_four_rows():
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    rows = [p["title"] for p in dash["panels"] if p["type"] == "row"]
    assert len(rows) == 4
    assert any("Drift" in r for r in rows) and any("fairness" in r for r in rows)
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))


def test_every_dashboard_query_uses_an_existing_metric():
    exposed = _exposed_names()
    for expr in _queries():
        without_strings = re.sub(r'"[^"]*"', "", expr)
        metrics = {t for t in re.findall(r"\b[a-z][a-z0-9_]*\b", without_strings)
                   if "_" in t and t not in PROMQL_FUNCTIONS}
        assert metrics, f"no metric found in {expr!r}"
        unknown = metrics - exposed
        assert not unknown, f"{expr!r} uses unknown metric(s) {unknown}"


def test_prometheus_scrapes_the_api_service():
    yaml = pytest.importorskip("yaml")
    prom = yaml.safe_load((ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    targets = [t for job in prom["scrape_configs"] for sc in job["static_configs"] for t in sc["targets"]]
    assert "api:8000" in targets
    assert {"api", "prometheus", "grafana"} <= set(compose["services"])
