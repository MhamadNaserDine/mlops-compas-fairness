"""Prometheus instrumentation (Course 8): /metrics and the RED metrics."""
import pytest

pytest.importorskip("prometheus_client")
import pandas as pd  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from prometheus_client import generate_latest  # noqa: E402

from compas_fairness import monitoring  # noqa: E402


@pytest.fixture()
def client():
    """A tiny app with the same instrumentation: no models or MLflow needed."""
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    @app.get("/boom")
    def boom():
        raise RuntimeError("simulated failure")

    monitoring.instrument(app)
    return TestClient(app, raise_server_exceptions=False)


def _value(text: str, line_start: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.startswith(line_start)]
    return float(lines[0].rsplit(" ", 1)[1]) if lines else 0.0


def test_metrics_endpoint_is_prometheus_text(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "http_requests_total" in r.text


def test_requests_are_counted_by_route_and_status(client):
    key = 'http_requests_total{endpoint="/ping",method="GET",status="200"}'
    before = _value(client.get("/metrics").text, key)
    client.get("/ping")
    client.get("/ping")
    assert _value(client.get("/metrics").text, key) == before + 2


def test_errors_are_counted_as_500(client):
    key = 'http_requests_total{endpoint="/boom",method="GET",status="500"}'
    before = _value(client.get("/metrics").text, key)
    client.get("/boom")
    assert _value(client.get("/metrics").text, key) == before + 1


def test_latency_histogram_and_no_raw_urls(client):
    client.get("/ping")
    client.get("/does-not-exist/12345")                 # unknown URL: no new series
    text = client.get("/metrics").text
    assert 'http_request_duration_seconds_bucket{endpoint="/ping"' in text
    assert "12345" not in text                          # cardinality trap avoided
    assert 'endpoint="unmatched"' in text


def test_builtin_pages_keep_their_route_name(client):
    client.get("/openapi.json")                          # FastAPI's own page, not an API route
    text = client.get("/metrics").text
    assert 'http_requests_total{endpoint="/openapi.json",method="GET",status="200"}' in text
    assert "http_requests_created" not in text           # timestamp series disabled


def _scored(rows):
    cols = ["age", "priors_count", "c_charge_degree", "race",
            "logreg_probability", "challenger_high_risk", "champion_high_risk"]
    return pd.DataFrame(rows, columns=cols)


def test_record_predictions_counts_decisions_inputs_and_agreement():
    versions = {"champion": "4", "challenger": "3"}
    text0 = generate_latest().decode()
    monitoring.record_predictions(_scored([
        (32, 2, "F", "Caucasian", 0.459, False, True),          # versions disagree
        (55, 0, "M", "African-American", 0.211, False, False),  # versions agree
    ]), versions)
    text = generate_latest().decode()
    champ_high_c = 'model_predictions_total{model_version="4",alias="champion",group="Caucasian",decision="high"}'
    assert _value(text, champ_high_c) == _value(text0, champ_high_c) + 1
    for agree, n in (("true", 1), ("false", 1)):
        key = f'model_shadow_comparisons_total{{agree="{agree}"}}'
        assert _value(text, key) == _value(text0, key) + n
    charge = 'model_input_charge_total{group="African-American",charge="M"}'
    assert _value(text, charge) == _value(text0, charge) + 1
    assert 'model_score_bucket{group="Caucasian",le="0.5"}' in text
    assert 'model_input_age_bucket{group="African-American",le="60.0"}' in text


def test_model_info_shows_loaded_versions():
    monitoring.set_model_info({"champion": "4", "challenger": "3"})
    text = generate_latest().decode()
    assert 'model_info{alias="champion",version="4"} 1.0' in text
    assert 'model_info{alias="challenger",version="3"} 1.0' in text
