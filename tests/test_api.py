"""The FastAPI app, with the models loaded from the MLflow registry."""
import pytest
from conftest import needs_registry

pytest.importorskip("mlflow")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

pytestmark = needs_registry
PERSON = {"age": 32, "priors_count": 2, "c_charge_degree": "F"}


@pytest.fixture(scope="module")
def client():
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
