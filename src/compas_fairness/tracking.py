"""Step g: log every model version to MLflow with per-group fairness metrics,
register the trained models, and set @champion / @challenger by the fairness gate.

Reads the results saved by steps c, d, e, f (run those first).
"""
import hashlib
import json

import fairlearn
import joblib
import mlflow
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from compas_fairness import config as cfg
from compas_fairness.mitigate import MODEL_NAME as TO_NAME
from compas_fairness.mitigate import TO_PATH
from compas_fairness.pyfunc_model import FairRiskModel
from compas_fairness.train_logreg import DECISION_THRESHOLD, FEATURES, MODEL_PATH, load_split

TRACKING_URI = "sqlite:///" + (cfg.PROJECT_ROOT / "mlflow.db").as_posix()
ARTIFACT_ROOT = (cfg.PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT = "compas-fairness"
REGISTERED_MODEL = "compas-risk"

PER_GROUP = ["n", "base_rate", "selection_rate", "TPR", "FPR", "FNR", "PPV"]
CI_METRICS = ["selection_rate", "TPR", "FPR", "FNR", "PPV"]
VERSION_TAG_KEYS = ["equalized_odds_difference", "FPR_diff", "TPR_diff",
                    "PPV_diff", "selection_rate_diff"]
PIP_REQS = [
    f"scikit-learn=={sklearn.__version__}",
    f"fairlearn=={fairlearn.__version__}",
    f"pandas=={pd.__version__}",
    f"joblib=={joblib.__version__}",
]


def setup():
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)


def common_params() -> dict:
    sha = hashlib.sha256(cfg.RAW_CSV.read_bytes()).hexdigest()
    return {
        "data_source": "ProPublica compas-analysis, compas-scores-two-years.csv",
        "data_sha256": sha,
        "filters": "ProPublica standard (|days_b_screening_arrest|<=30, is_recid!=-1, "
                   "c_charge_degree!=O, score_text!=N/A)",
        "groups": ",".join(cfg.GROUPS),
        "sensitive_attribute": cfg.SENSITIVE,
        "target": cfg.TARGET,
        "split": f"stratified (race x target) {int((1-cfg.TEST_SIZE)*100)}/{int(cfg.TEST_SIZE*100)}",
        "seed": cfg.SEED,
        "evaluation_split": "test",
    }


def load_results(name: str):
    table = pd.read_csv(cfg.TABLES_DIR / f"{name}_by_group.csv")
    with open(cfg.TABLES_DIR / f"{name}_summary.json") as f:
        summary = json.load(f)
    return table, summary


def log_fairness(table: pd.DataFrame, summary: dict) -> bool:
    """Per-group metrics (with group size and CIs) + between-group differences."""
    for _, r in table.iterrows():
        g = r["group"]
        for m in PER_GROUP:
            mlflow.log_metric(f"{g}/{m}", float(r[m]))
        for m in CI_METRICS:
            mlflow.log_metric(f"{g}/{m}_ci_low", float(r[f"{m}_ci_low"]))
            mlflow.log_metric(f"{g}/{m}_ci_high", float(r[f"{m}_ci_high"]))
    for k, v in summary.items():
        if k != "model":
            mlflow.log_metric(k, float(v))
    passes = summary["equalized_odds_difference"] <= cfg.EOD_GATE
    mlflow.set_tag("fairness_gate", f"EOD <= {cfg.EOD_GATE}: {'pass' if passes else 'fail'}")
    return passes


def log_files(figures, tables):
    for f in figures:
        mlflow.log_artifact(str(cfg.FIGURES_DIR / f), artifact_path="figures")
    for t in tables:
        mlflow.log_artifact(str(cfg.TABLES_DIR / t), artifact_path="tables")


def registered_version(info, run_id: str, client: MlflowClient) -> str:
    v = getattr(info, "registered_model_version", None)
    if v is None:
        v = client.search_model_versions(f"run_id='{run_id}'")[0].version
    return str(v)


def run_vendor():
    table, summary = load_results("vendor_decile_ge5")
    with mlflow.start_run(run_name="vendor_decile_ge5"):
        mlflow.log_params({**common_params(),
                           "model_type": "vendor COMPAS score (not trained here)",
                           "score": cfg.VENDOR_SCORE,
                           "high_risk_rule": f"{cfg.VENDOR_SCORE} >= {cfg.VENDOR_THRESHOLD}"})
        passes = log_fairness(table, summary)
        log_files(["calibration_vendor.png", "label_calibration.png"],
                  ["vendor_decile_ge5_by_group.csv", "vendor_decile_ge5_summary.json",
                   "calibration_vendor.csv", "data_summary.csv"])
    print(f"Logged run vendor_decile_ge5 (baseline, not registered) - gate: "
          f"{'pass' if passes else 'fail'}")
    return summary, passes


def run_logreg(client, X_test):
    model = joblib.load(MODEL_PATH)
    table, summary = load_results("logreg")
    with mlflow.start_run(run_name="logreg") as run:
        mlflow.log_params({**common_params(),
                           "model_type": "LogisticRegression (sklearn Pipeline)",
                           "features": ",".join(FEATURES),
                           "uses_race_as_feature": False,
                           "decision_threshold": DECISION_THRESHOLD})
        passes = log_fairness(table, summary)
        log_files(["calibration_logreg.png", "label_calibration.png",
                   "mitigation_rates_before_after.png"],
                  ["logreg_by_group.csv", "logreg_summary.json",
                   "calibration_logreg.csv", "calibration_summary.json", "data_summary.csv"])
        info = mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_test, model.predict(X_test)),
            input_example=X_test.head(5),
            pip_requirements=PIP_REQS,
            registered_model_name=REGISTERED_MODEL,
        )
    version = registered_version(info, run.info.run_id, client)
    print(f"Logged run logreg -> {REGISTERED_MODEL} v{version} - gate: "
          f"{'pass' if passes else 'fail'}")
    return version, summary, passes


def run_threshold_optimizer(client, X_test, A_test):
    table, summary = load_results(TO_NAME)
    example = pd.concat([X_test, A_test], axis=1).head(5)
    with mlflow.start_run(run_name=TO_NAME) as run:
        mlflow.log_params({**common_params(),
                           "model_type": "LogisticRegression + Fairlearn ThresholdOptimizer",
                           "features": ",".join(FEATURES),
                           "uses_race_at_prediction": True,
                           "constraints": "equalized_odds",
                           "objective": "balanced_accuracy_score",
                           "predict_method": "predict_proba",
                           "prefit": True})
        passes = log_fairness(table, summary)
        log_files(["mitigation_rates_before_after.png", "label_calibration.png",
                   "calibration_logreg.png"],
                  [f"{TO_NAME}_by_group.csv", f"{TO_NAME}_summary.json",
                   "mitigation_before_after.csv", "label_calibration.csv", "data_summary.csv"])
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FairRiskModel(),
            artifacts={"threshold_optimizer": str(TO_PATH)},
            input_example=example,
            pip_requirements=PIP_REQS,
            registered_model_name=REGISTERED_MODEL,
        )
    version = registered_version(info, run.info.run_id, client)
    print(f"Logged run {TO_NAME} -> {REGISTERED_MODEL} v{version} - gate: "
          f"{'pass' if passes else 'fail'}")
    return version, summary, passes


def tag_version(client, version, summary, passes):
    for k in VERSION_TAG_KEYS:
        client.set_model_version_tag(REGISTERED_MODEL, version, k, f"{summary[k]:.4f}")
    client.set_model_version_tag(REGISTERED_MODEL, version, "fairness_gate",
                                 f"EOD <= {cfg.EOD_GATE}: {'pass' if passes else 'fail'}")
    client.set_model_version_tag(REGISTERED_MODEL, version, "fairness_definition",
                                 "equalized odds (equal TPR and FPR across groups)")
    client.set_model_version_tag(REGISTERED_MODEL, version, "evaluation_split",
                                 "test (30%, stratified race x target, seed 42)")


def main():
    setup()
    client = MlflowClient()
    X_test, _, A_test = load_split(cfg.TEST_CSV)

    run_vendor()
    lr_v, lr_s, lr_pass = run_logreg(client, X_test)
    to_v, to_s, to_pass = run_threshold_optimizer(client, X_test, A_test)

    tag_version(client, lr_v, lr_s, lr_pass)
    tag_version(client, to_v, to_s, to_pass)
    client.update_registered_model(
        REGISTERED_MODEL,
        description="Two-year recidivism risk (COMPAS data, ProPublica). "
                    f"Promotion gate: equalized-odds difference <= {cfg.EOD_GATE} on the test split.",
    )

    # Aliases decided by the fairness quality gate
    if to_pass:
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", to_v)
        client.set_registered_model_alias(REGISTERED_MODEL, "challenger", lr_v)
        print(f"\n@champion   -> v{to_v} ({TO_NAME}, EOD {to_s['equalized_odds_difference']:.3f})")
        print(f"@challenger -> v{lr_v} (logreg, EOD {lr_s['equalized_odds_difference']:.3f})")
    elif lr_pass:
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", lr_v)
        client.set_registered_model_alias(REGISTERED_MODEL, "challenger", to_v)
        print(f"\n@champion -> v{lr_v} (logreg)")
    else:
        print("\nNo model passes the fairness gate: no @champion set.")

    print(f"\nOpen the UI with:  uv run mlflow ui --backend-store-uri {TRACKING_URI}")


if __name__ == "__main__":
    main()
