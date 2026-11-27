"""Step i: demo API for the COMPAS fairness project.

Loads both registered models from the MLflow registry:
  @challenger = v1, logistic regression, one cut-off (p >= 0.5) for everyone
  @champion   = v2, logistic regression + ThresholdOptimizer (equalized odds), needs race

Run:  uv run uvicorn app.main:app --reload
Open: http://127.0.0.1:8000/docs
Data source: ProPublica compas-analysis (2016).
"""
import json
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from compas_fairness import config as cfg
from compas_fairness.tracking import REGISTERED_MODEL, TRACKING_URI
from compas_fairness.train_logreg import DECISION_THRESHOLD, FEATURES

MODELS: dict = {}
AUDITED = ["vendor_decile_ge5", "logreg", "logreg_threshold_optimizer"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load @champion and @challenger from the MLflow registry at startup."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    for alias in ("champion", "challenger"):
        MODELS[f"{alias}_version"] = client.get_model_version_by_alias(REGISTERED_MODEL, alias).version
    MODELS["champion"] = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@champion")
    MODELS["challenger"] = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@challenger")
    yield
    MODELS.clear()


app = FastAPI(
    title="COMPAS fairness demo",
    description="Equalized odds vs calibration on COMPAS (ProPublica data). "
                "Educational demo only: not for real decisions.",
    lifespan=lifespan,
)


class Features(BaseModel):
    age: int = Field(..., ge=18, le=100, examples=[28])
    priors_count: int = Field(..., ge=0, le=40, examples=[2])
    c_charge_degree: Literal["F", "M"] = Field(..., description="F = felony, M = misdemeanor")


class Defendant(Features):
    race: Literal["African-American", "Caucasian"]


def score(d: Defendant) -> dict:
    df = pd.DataFrame([d.model_dump()])
    proba = float(MODELS["challenger"].predict_proba(df[FEATURES])[:, 1][0])
    champ = MODELS["champion"].predict(df)
    return {
        "logreg_probability": round(proba, 3),
        f"v{MODELS['challenger_version']}_challenger_logreg": {
            "high_risk": proba >= DECISION_THRESHOLD,
            "rule": f"high risk if p >= {DECISION_THRESHOLD}, same cut-off for everyone",
        },
        f"v{MODELS['champion_version']}_champion_threshold_optimizer": {
            "high_risk": bool(champ["high_risk"].iloc[0]),
            "rule": "group-specific cut-offs (equalized odds); uses race at prediction time",
        },
    }


@app.get("/")
def info():
    return {
        "project": "F1 - The impossibility result in practice (COMPAS)",
        "registered_model": REGISTERED_MODEL,
        "champion": f"v{MODELS['champion_version']} (LR + ThresholdOptimizer)",
        "challenger": f"v{MODELS['challenger_version']} (LR, one cut-off)",
        "data_source": "ProPublica, compas-analysis (2016), compas-scores-two-years.csv",
        "warning": "Educational demo. Not for real pre-trial decisions.",
    }


@app.post("/predict")
def predict(d: Defendant):
    """Risk decision for one defendant, by both registered model versions."""
    return {"input": d.model_dump(), **score(d)}


@app.post("/what-if")
def what_if(f: Features):
    """Same person, both groups: does the decision change with race only?"""
    results = {g: score(Defendant(**f.model_dump(), race=g)) for g in cfg.GROUPS}
    champ_key = f"v{MODELS['champion_version']}_champion_threshold_optimizer"
    differs = len({r[champ_key]["high_risk"] for r in results.values()}) > 1
    return {
        "input": f.model_dump(),
        "by_group": results,
        "champion_decision_depends_on_race": differs,
        "note": "The LR probability is identical (race is not a feature); "
                "only the champion's cut-off depends on race.",
    }


@app.get("/fairness")
def fairness():
    """Per-group audit results on the test split, for the three audited models."""
    cols = ["group", "n", "base_rate", "selection_rate", "TPR", "FPR", "FNR", "PPV"]
    out = {}
    for name in AUDITED:
        t = pd.read_csv(cfg.TABLES_DIR / f"{name}_by_group.csv")
        with open(cfg.TABLES_DIR / f"{name}_summary.json") as fh:
            s = json.load(fh)
        out[name] = {
            "per_group": t[cols].round(3).to_dict(orient="records"),
            "equalized_odds_difference": round(s["equalized_odds_difference"], 3),
            "PPV_diff": round(s["PPV_diff"], 3),
        }
    return {"split": "test", "fairness_gate": f"EOD <= {cfg.EOD_GATE}", "models": out}


@app.get("/model-card", response_class=PlainTextResponse)
def model_card():
    return (cfg.MODEL_CARD_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")