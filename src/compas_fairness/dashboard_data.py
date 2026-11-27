"""Data for the interactive dashboard (app/static/dashboard.html).

Pure pandas / numpy: no MLflow or FastAPI imports, so it is easy to test.
Everything is computed on the TEST split, as in the rest of the project.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compas_fairness import config as cfg

FEATURES = cfg.NUM_FEATURES + cfg.CAT_FEATURES
AUDITED = ["vendor_decile_ge5", "logreg", "logreg_threshold_optimizer"]


def _records(path: Path) -> list:
    """CSV -> list of dicts, JSON-safe (NaN becomes null)."""
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def _json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _threshold(op) -> float:
    t = getattr(op, "threshold", None)
    if t is None:                      # fallback: parse text like "[>0.5008]"
        t = str(op).strip("[]<>= ")
    return float(t)


def decision_rules(fair) -> dict:
    """ThresholdOptimizer's rule per group, as plain numbers."""
    rules = {}
    for g, r in fair.interpolated_thresholder_.interpolation_dict.items():
        rules[g] = {
            "p_ignore": float(r.get("p_ignore", 0.0)),
            "prediction_constant": float(r.get("prediction_constant", 0.0)),
            "cutoffs": [
                {"threshold": _threshold(r["operation0"]), "weight": float(r["p0"])},
                {"threshold": _threshold(r["operation1"]), "weight": float(r["p1"])},
            ],
        }
    return rules


def test_predictions(model, fair) -> dict:
    """One entry per test defendant: group, outcome, LR probability, vendor decile,
    champion decision. The Threshold lab recomputes every metric from these."""
    test = pd.read_csv(cfg.TEST_CSV)
    X, A = test[FEATURES], test[cfg.SENSITIVE]
    proba = model.predict_proba(X)[:, 1]
    champion = np.asarray(fair.predict(X, sensitive_features=A, random_state=cfg.SEED)).astype(int)
    return {
        "group": A.tolist(),
        "y": test[cfg.TARGET].astype(int).tolist(),
        "proba": np.round(proba, 5).tolist(),
        "decile": test[cfg.VENDOR_SCORE].astype(int).tolist(),
        "champion": champion.tolist(),
    }


def overall_accuracy(preds: dict) -> dict:
    """Accuracy and balanced accuracy of the three audited models (test split)."""
    y = np.asarray(preds["y"])
    decisions = {
        "vendor_decile_ge5": (np.asarray(preds["decile"]) >= cfg.VENDOR_THRESHOLD).astype(int),
        "logreg": (np.asarray(preds["proba"]) >= 0.5).astype(int),
        "logreg_threshold_optimizer": np.asarray(preds["champion"]),
    }
    out = {}
    for name, d in decisions.items():
        tpr = ((d == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
        tnr = ((d == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
        out[name] = {"accuracy": float((d == y).mean()), "balanced_accuracy": float((tpr + tnr) / 2)}
    return out


def results_bundle(accuracy: dict, rules: dict, versions: dict) -> dict:
    """Everything the dashboard draws, read from the pipeline's saved results."""
    t = cfg.TABLES_DIR
    models = {}
    for name in AUDITED:
        summary = _json(t / f"{name}_summary.json")
        summary.update(accuracy.get(name, {}))
        models[name] = {"per_group": _records(t / f"{name}_by_group.csv"), "summary": summary}
    return {
        "versions": versions,
        "gate": cfg.EOD_GATE,
        "seed": cfg.SEED,
        "data_summary": _records(t / "data_summary.csv"),
        "models": models,
        "calibration": {"vendor": _records(t / "calibration_vendor.csv"),
                        "logreg": _records(t / "calibration_logreg.csv")},
        "calibration_summary": _json(t / "calibration_summary.json"),
        "label_calibration": _records(t / "label_calibration.csv"),
        "rules": rules,
    }


def sample_defendants(n: int = 25, seed: int = cfg.SEED) -> list:
    """A random sample of test defendants (inputs + actual outcome) for batch demos."""
    test = pd.read_csv(cfg.TEST_CSV)
    s = test.sample(n=min(n, len(test)), random_state=seed)
    cols = FEATURES + [cfg.SENSITIVE, cfg.TARGET]
    return json.loads(s[cols].to_json(orient="records"))
