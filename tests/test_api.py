"""The FastAPI app, with the models loaded from the MLflow registry."""
import os

import pytest
from conftest import needs_registry

pytest.importorskip("mlflow")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

pytestmark = needs_registry
PERSON = {"age": 32, "priors_count": 2, "c_charge_degree": "F"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["COMPAS_LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))   # keep test logs out of logs/
    from app.main import app
    with TestClient(app) as c:      # runs the startup code: loads @champion / @challenger
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["champion"].startswith("v")


def test_dashboard_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "COMPAS fairness console" in r.text


def test_predict_requires_race(client):
    assert client.post("/predict", json=PERSON).status_code == 422


def test_predict_returns_both_versions(client):
    body = client.post("/predict", json={**PERSON, "race": "Caucasian"}).json()
    assert 0 <= body["logreg_probability"] <= 1
    assert any(k.endswith("_challenger_logreg") for k in body)
    assert any(k.endswith("_champion_threshold_optimizer") for k in body)


def test_what_if_same_score_for_both_groups(client):
    body = client.post("/what-if", json=PERSON).json()
    probs = {g: r["logreg_probability"] for g, r in body["by_group"].items()}
    assert len(set(probs.values())) == 1          # race is not a feature of the model


def test_what_if_demo_case_depends_on_race(client):
    """The documented demo case: p = 0.459 falls between the two groups' cut-offs."""
    assert client.post("/what-if", json=PERSON).json()["champion_decision_depends_on_race"] is True


def test_batch_scoring(client):
    rows = [
        {**PERSON, "race": "African-American"},
        {**PERSON, "race": "Caucasian"},
        {**PERSON, "age": 60, "race": "Caucasian"},
    ]
    results = client.post("/api/predict-batch", json={"rows": rows}).json()["results"]
    assert len(results) == 3
    assert {"logreg_probability", "challenger_high_risk", "champion_high_risk"} <= set(results[0])


def test_batch_rejects_invalid_rows(client):
    assert client.post("/api/predict-batch", json={"rows": [{**PERSON, "race": "Other"}]}).status_code == 422


def test_fairness_and_registry_endpoints(client):
    models = set(client.get("/fairness").json()["models"])
    assert models == {"vendor_decile_ge5", "logreg", "logreg_threshold_optimizer"}
    versions = client.get("/api/registry").json()["versions"]
    assert any("champion" in v["aliases"] for v in versions)


def _metric(client, key):
    lines = [ln for ln in client.get("/metrics").text.splitlines() if ln.startswith(key)]
    return float(lines[0].rsplit(" ", 1)[1]) if lines else 0.0


def test_predictions_are_recorded_but_what_if_is_not(client):
    """Real traffic (/predict) feeds the model metrics; the /what-if demo tool does not."""
    key = 'model_shadow_comparisons_total{agree="'
    total = lambda: _metric(client, key + 'true"}') + _metric(client, key + 'false"}')  # noqa: E731
    before = total()
    client.post("/predict", json={**PERSON, "race": "Caucasian"})
    assert total() == before + 1
    client.post("/what-if", json=PERSON)
    assert total() == before + 1
    assert 'model_info{alias="champion"' in client.get("/metrics").text


def test_drift_endpoint_reports_psi_after_enough_traffic(client):
    """Course 8: no drift score on a tiny window; PSI and KS D once 100+ defendants are scored."""
    rows = [{**PERSON, "age": 20 + i % 40, "race": "African-American" if i % 2 else "Caucasian"} for i in range(120)]
    client.post("/api/predict-batch", json={"rows": rows})
    status = client.get("/api/drift").json()
    assert status["window_size"] >= 100 and status["reference_size"] > 1000
    assert {"score", "age", "priors_count", "decision"} <= set(status["signals"])
    assert "drift_psi{signal=\"age\"}" in client.get("/metrics").text


def test_delayed_label_is_joined_by_request_id(client):
    """Course 8: log every prediction with an ID, join the true outcome when it arrives."""
    body = client.post("/predict", json={**PERSON, "race": "African-American"}).json()
    rid = body["request_id"]
    before = client.get("/api/performance").json()["labels_received"]
    assert client.post("/feedback", json={"request_id": rid, "two_year_recid": 1}).json() == {"joined": True}
    assert client.post("/feedback", json={"request_id": rid, "two_year_recid": 1}).status_code == 404
    assert client.get("/api/performance").json()["labels_received"] == before + 1


def test_live_fairness_after_enough_labels(client):
    rows = [{**PERSON, "age": 20 + i % 45, "priors_count": i % 6,
             "race": "African-American" if i % 2 else "Caucasian"} for i in range(160)]
    results = client.post("/api/predict-batch", json={"rows": rows}).json()["results"]
    items = [{"request_id": r["request_id"], "two_year_recid": int(i % 3 == 0)} for i, r in enumerate(results)]
    assert client.post("/api/feedback-batch", json={"items": items}).json()["joined"] == 160
    champ = client.get("/api/performance").json()["models"]["champion"]
    assert champ["equalized_odds_difference"] is not None
    assert "fpr" in champ["groups"]["Caucasian"]
    assert 'fairness_eod{alias="champion"}' in client.get("/metrics").text


def test_admin_reload_keeps_serving_the_same_versions_when_no_alias_moved(client):
    before = client.get("/api/registry").json()
    body = client.post("/api/admin/reload").json()
    assert body["changed"] is False
    assert body["versions"] == body["previous"]
    champion = next(v["version"] for v in before["versions"] if "champion" in v["aliases"])
    assert int(body["versions"]["champion"]) == champion
    # still scores after the reload
    r = client.post("/predict", json={**PERSON, "race": "Caucasian"})
    assert r.status_code == 200
