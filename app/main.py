"""Demo API + interactive dashboard for the COMPAS fairness project.

Loads both registered models from the MLflow registry:
  @challenger = logistic regression, one cut-off (p >= 0.5) for everyone
  @champion   = logistic regression + ThresholdOptimizer (equalized odds), needs race

Run:  uv run uvicorn app.main:app --reload
Open: http://127.0.0.1:8000/          (dashboard application)
      http://127.0.0.1:8000/docs      (API documentation)
Data source: ProPublica compas-analysis (2016).
"""
import asyncio
import json
import os
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from compas_fairness import config as cfg
from compas_fairness import dashboard_data as dd
from compas_fairness import drift, monitoring, prediction_log
from compas_fairness.mitigate import TO_PATH
from compas_fairness.tracking import REGISTERED_MODEL, TRACKING_URI
from compas_fairness.train_logreg import DECISION_THRESHOLD, FEATURES, MODEL_PATH

STATIC = Path(__file__).parent / "static"
STATE: dict = {}


def load_models() -> dict:
    """Load whatever @champion / @challenger point to now (at start-up and on /api/admin/reload)."""
    client = MlflowClient()
    versions = {
        alias: client.get_model_version_by_alias(REGISTERED_MODEL, alias).version
        for alias in ("champion", "challenger")
    }
    champion = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@champion")
    challenger = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@challenger")
    # swap only after both loaded, so a failed reload leaves the old models serving
    STATE.update(versions=versions, champion=champion, challenger=challenger)
    monitoring.set_model_info(versions)
    return versions


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load @champion / @challenger from the MLflow registry and precompute dashboard data."""
    mlflow.set_tracking_uri(TRACKING_URI)
    load_models()

    fair = joblib.load(TO_PATH)
    STATE["test_predictions"] = dd.test_predictions(joblib.load(MODEL_PATH), fair)
    # Drift reference = the test split scored by the models (Course 8)
    STATE["drift"] = drift.DriftMonitor(drift.reference_frame(STATE["test_predictions"]))
    # Prediction log + delayed labels (Course 8); COMPAS_LOG_DIR lets tests use a temp folder
    STATE["log"] = prediction_log.PredictionLog(Path(os.environ.get("COMPAS_LOG_DIR", cfg.PROJECT_ROOT / "logs")))
    STATE["bundle"] = dd.results_bundle(
        accuracy=dd.overall_accuracy(STATE["test_predictions"]),
        rules=dd.decision_rules(fair),
        versions=STATE["versions"],
    )
    if os.environ.get("COMPAS_OPEN_BROWSER") == "1":   # set when run as a script
        asyncio.get_running_loop().call_later(0.5, webbrowser.open, "http://127.0.0.1:8000")
    yield
    STATE.clear()


app = FastAPI(
    title="COMPAS fairness demo",
    description="Equalized odds vs calibration on COMPAS (ProPublica data). "
                "Educational demo only: not for real decisions. Dashboard at /.",
    lifespan=lifespan,
)
monitoring.instrument(app)   # Prometheus metrics on /metrics (Course 8)


# ---------- Schemas ----------
class Features(BaseModel):
    age: int = Field(..., ge=18, le=100, examples=[32])
    priors_count: int = Field(..., ge=0, le=40, examples=[2])
    c_charge_degree: Literal["F", "M"] = Field(..., description="F = felony, M = misdemeanor")


class Defendant(Features):
    race: Literal["African-American", "Caucasian"]


class Batch(BaseModel):
    rows: list[Defendant] = Field(..., min_length=1, max_length=5000)


class Feedback(BaseModel):
    request_id: str = Field(..., min_length=8, max_length=64)
    two_year_recid: Literal[0, 1] = Field(..., description="True outcome: 1 = re-offended within two years")


class FeedbackBatch(BaseModel):
    items: list[Feedback] = Field(..., min_length=1, max_length=5000)


# ---------- Scoring ----------
def score_frame(df: pd.DataFrame, record: bool = True) -> pd.DataFrame:
    """Score many defendants with both registered versions.

    record=True: real traffic, recorded in the model metrics (Course 8, layer 3).
    """
    proba = STATE["challenger"].predict_proba(df[FEATURES])[:, 1]
    champ = STATE["champion"].predict(df[FEATURES + [cfg.SENSITIVE]])
    out = df.copy()
    out["logreg_probability"] = proba.round(3)
    out["challenger_high_risk"] = proba >= DECISION_THRESHOLD
    out["champion_high_risk"] = champ["high_risk"].astype(bool).to_numpy()
    if record:
        monitoring.record_predictions(out, STATE["versions"])
        STATE["drift"].update(out)
        out["request_id"] = STATE["log"].log_predictions(out, STATE["versions"])
    return out


def score(d: Defendant, record: bool = True) -> dict:
    r = score_frame(pd.DataFrame([d.model_dump()]), record=record).iloc[0]
    v = STATE["versions"]
    return {
        **({"request_id": r["request_id"]} if record else {}),
        "logreg_probability": float(r["logreg_probability"]),
        f"v{v['challenger']}_challenger_logreg": {
            "high_risk": bool(r["challenger_high_risk"]),
            "rule": f"high risk if p >= {DECISION_THRESHOLD}, same cut-off for everyone",
        },
        f"v{v['champion']}_champion_threshold_optimizer": {
            "high_risk": bool(r["champion_high_risk"]),
            "rule": "group-specific cut-offs (equalized odds); uses race at prediction time",
        },
    }


# ---------- Pages ----------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return (STATIC / "dashboard.html").read_text(encoding="utf-8")


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    return home()


# ---------- Public API (also used by the dashboard) ----------
@app.get("/api/health")
def health():
    v = STATE["versions"]
    return {"status": "ok", "registered_model": REGISTERED_MODEL,
            "champion": f"v{v['champion']} (LR + ThresholdOptimizer)",
            "challenger": f"v{v['challenger']} (LR, one cut-off)",
            "data_source": "ProPublica, compas-analysis (2016), compas-scores-two-years.csv",
            "warning": "Educational demo. Not for real pre-trial decisions."}


@app.post("/predict")
def predict(d: Defendant):
    """Risk decision for one defendant, by both registered model versions."""
    return {"input": d.model_dump(), **score(d)}


@app.post("/what-if")
def what_if(f: Features):
    """Same person, both groups: does the decision change with race only?"""
    # A demo tool, not real traffic: the same person scored twice is not recorded in the metrics.
    results = {g: score(Defendant(**f.model_dump(), race=g), record=False) for g in cfg.GROUPS}
    champ_key = f"v{STATE['versions']['champion']}_champion_threshold_optimizer"
    differs = len({r[champ_key]["high_risk"] for r in results.values()}) > 1
    return {
        "input": f.model_dump(),
        "by_group": results,
        "champion_decision_depends_on_race": differs,
        "note": "The LR probability is identical (race is not a feature); "
                "only the champion's cut-off depends on race.",
    }


@app.post("/api/predict-batch")
def predict_batch(b: Batch):
    """Score up to 5,000 defendants at once with both versions."""
    df = score_frame(pd.DataFrame([r.model_dump() for r in b.rows]))
    return {"versions": STATE["versions"], "results": json.loads(df.to_json(orient="records"))}


@app.get("/fairness")
def fairness():
    """Per-group audit results on the test split, for the three audited models."""
    cols = ["group", "n", "base_rate", "selection_rate", "TPR", "FPR", "FNR", "PPV"]
    out = {}
    for name, m in STATE["bundle"]["models"].items():
        out[name] = {
            "per_group": [{k: r[k] for k in cols} for r in m["per_group"]],
            "equalized_odds_difference": round(m["summary"]["equalized_odds_difference"], 3),
            "PPV_diff": round(m["summary"]["PPV_diff"], 3),
        }
    return {"split": "test", "fairness_gate": f"EOD <= {cfg.EOD_GATE}", "models": out}


@app.post("/feedback")
def feedback(f: Feedback):
    """Send the true outcome of an earlier prediction (delayed label), using its request_id."""
    if not STATE["log"].add_feedback(f.request_id, f.two_year_recid):
        raise HTTPException(404, "Unknown request_id, or its outcome was already received.")
    return {"joined": True}


@app.post("/api/feedback-batch")
def feedback_batch(b: FeedbackBatch):
    """Send many true outcomes at once; returns how many were joined to a prediction."""
    joined = sum(STATE["log"].add_feedback(i.request_id, i.two_year_recid, publish=False) for i in b.items)
    STATE["log"].publish()
    return {"joined": joined, "unknown_or_duplicate": len(b.items) - joined}


@app.get("/api/performance")
def performance():
    """Live accuracy and per-group fairness (TPR, FPR, PPV, EOD) on predictions whose outcome arrived."""
    return STATE["log"].performance()


@app.get("/api/drift")
def drift_status():
    """Drift of the last production defendants vs the test-split reference (PSI, KS D)."""
    return STATE["drift"].status()


@app.get("/model-card", response_class=PlainTextResponse)
def model_card():
    return (cfg.MODEL_CARD_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")


# ---------- Dashboard data ----------
@app.get("/api/results", include_in_schema=False)
def results():
    return STATE["bundle"]


@app.get("/api/dashboard-data", include_in_schema=False)
def dashboard_data():
    return STATE["bundle"]


@app.get("/api/test-predictions", include_in_schema=False)
def test_predictions():
    return STATE["test_predictions"]


@app.get("/api/sample")
def sample(n: int = Query(25, ge=1, le=500)):
    """Random defendants from the test split (inputs + actual outcome), for batch demos."""
    return {"rows": dd.sample_defendants(n)}


@app.get("/api/registry")
def registry():
    """All versions of the registered model, with aliases and fairness tags (live from MLflow)."""
    client = MlflowClient()
    # Aliases live on the registered model ({alias: version}); search results don't include them
    aliases: dict[int, list[str]] = {}
    for alias, ver in (client.get_registered_model(REGISTERED_MODEL).aliases or {}).items():
        aliases.setdefault(int(ver), []).append(alias)
    versions = []
    for mv in client.search_model_versions(f"name='{REGISTERED_MODEL}'"):
        try:
            run_name = client.get_run(mv.run_id).info.run_name
        except Exception:
            run_name = None
        versions.append({
            "version": int(mv.version),
            "aliases": sorted(aliases.get(int(mv.version), [])),
            "run_id": mv.run_id,
            "run_name": run_name,
            "created": mv.creation_timestamp,
            "status": mv.status,
            "description": mv.description or "",
            "tags": dict(mv.tags or {}),
        })
    versions.sort(key=lambda v: -v["version"])
    return {"name": REGISTERED_MODEL, "versions": versions}


@app.post("/api/admin/reload")
def reload_models():
    """Reload @champion / @challenger from the registry after an alias move (rollback, promotion).

    No rebuild, no restart: `compas-model rollback --reload http://localhost:8000` calls this.
    Demo only: a real deployment would protect admin endpoints with authentication.
    """
    before = dict(STATE["versions"])
    try:
        versions = load_models()
    except Exception as e:      # registry or model files unavailable: keep serving the old models
        raise HTTPException(status_code=503, detail=f"reload failed, still serving {before}: {e}") from e
    STATE["bundle"]["versions"] = versions          # dashboard shows the new version
    return {"previous": before, "versions": versions, "changed": before != versions}


if __name__ == "__main__":
    # Run the dashboard directly: python app/main.py (or PyCharm's Run button).
    # The browser opens automatically once the models are loaded.
    import uvicorn

    os.environ["COMPAS_OPEN_BROWSER"] = "1"
    uvicorn.run(app, host="127.0.0.1", port=8000)
