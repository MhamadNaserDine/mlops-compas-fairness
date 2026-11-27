"""Step h: fill the model card template with the real numbers (test split)
and log it to MLflow with the @champion model version.

Template: model_card/MODEL_CARD_TEMPLATE.md (text written by hand)
Output:   model_card/MODEL_CARD.md          (generated, do not edit by hand)
"""
import hashlib
import json
from datetime import date
from string import Template

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from compas_fairness import config as cfg
from compas_fairness.mitigate import MODEL_NAME as TO_NAME
from compas_fairness.mitigate import TO_PATH
from compas_fairness.tracking import REGISTERED_MODEL, TRACKING_URI
from compas_fairness.train_logreg import DECISION_THRESHOLD, MODEL_PATH, load_split
from compas_fairness.vendor_audit import vendor_predict

TEMPLATE_PATH = cfg.MODEL_CARD_DIR / "MODEL_CARD_TEMPLATE.md"
CARD_PATH = cfg.MODEL_CARD_DIR / "MODEL_CARD.md"
AA, C = cfg.GROUPS
MODELS = {
    "vendor_decile_ge5": "Vendor (decile ≥ 5)",
    "logreg": "Own LR (p ≥ 0.5)",
    TO_NAME: "Own LR + ThresholdOptimizer",
}


def f3(x) -> str:
    return f"{float(x):.3f}"


def with_ci(row, m) -> str:
    return f"{row[m]:.3f} [{row[m + '_ci_low']:.3f}, {row[m + '_ci_high']:.3f}]"


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def load_results(name):
    table = pd.read_csv(cfg.TABLES_DIR / f"{name}_by_group.csv").set_index("group")
    with open(cfg.TABLES_DIR / f"{name}_summary.json") as f:
        summary = json.load(f)
    return table, summary


def overall_accuracy(fair) -> dict:
    """Accuracy and balanced accuracy of the three models on the test split."""
    test = pd.read_csv(cfg.TEST_CSV)
    X_test, y_test, A_test = load_split(cfg.TEST_CSV)
    model = joblib.load(MODEL_PATH)
    preds = {
        "vendor_decile_ge5": vendor_predict(test),
        "logreg": (model.predict_proba(X_test)[:, 1] >= DECISION_THRESHOLD).astype(int),
        TO_NAME: np.asarray(fair.predict(X_test, sensitive_features=A_test,
                                         random_state=cfg.SEED)).astype(int),
    }
    return {m: (accuracy_score(y_test, p), balanced_accuracy_score(y_test, p))
            for m, p in preds.items()}


def _threshold(op) -> float:
    t = getattr(op, "threshold", None)
    if t is None:                      # fallback: parse text like "[>0.5008]"
        t = str(op).strip("[]<>= ")
    return float(t)


def describe_rules(fair):
    """Plain-English description of ThresholdOptimizer's rule per group."""
    try:
        rules = fair.interpolated_thresholder_.interpolation_dict
    except AttributeError:
        return f"`{fair.interpolated_thresholder_}`", {}
    lines, p_ignore = [], {}
    for g, r in rules.items():
        p_ign = float(r.get("p_ignore", 0.0))
        const = float(r.get("prediction_constant", 0.0))
        t0, t1 = _threshold(r["operation0"]), _threshold(r["operation1"])
        p0, p1 = float(r["p0"]), float(r["p1"])
        text = (f"- **{g}:** use the LR score with probability {1 - p_ign:.2f}: "
                f"high risk if p > {t0:.3f} ({p0:.0%} of the time) "
                f"or p > {t1:.3f} ({p1:.0%} of the time)")
        if p_ign > 1e-9:
            text += (f"; with probability {p_ign:.2f}, ignore the score and label "
                     f"high risk at random with probability {const:.3f}")
        lines.append(text + ".")
        p_ignore[g] = p_ign
    return "\n".join(lines), p_ignore


def main():
    # --- Champion version in the MLflow registry ---
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
    print(f"@champion = {REGISTERED_MODEL} v{mv.version} (run {mv.run_id})")

    # --- Saved results from steps b-f ---
    vt, vs = load_results("vendor_decile_ge5")
    lt, ls = load_results("logreg")
    tt, ts = load_results(TO_NAME)
    data = pd.read_csv(cfg.TABLES_DIR / "data_summary.csv")
    label_cal = pd.read_csv(cfg.TABLES_DIR / "label_calibration.csv")
    with open(cfg.TABLES_DIR / "calibration_summary.json") as f:
        cal = json.load(f)
    fair = joblib.load(TO_PATH)
    acc = overall_accuracy(fair)
    rules_text, p_ignore = describe_rules(fair)
    n_of = lambda split: int(data.query("split == @split and group == 'All'")["n"].iloc[0])

    # --- Tables ---
    data_table = md_table(
        ["Split", "Group", "n", "Recidivists", "Base rate"],
        [[r.split, r.group, int(r.n), int(r.recidivists), f3(r.base_rate)]
         for r in data.itertuples()],
    )
    metric_rows = []
    for name, title in MODELS.items():
        t = load_results(name)[0]
        for g in cfg.GROUPS:
            r = t.loc[g]
            metric_rows.append([title, g, int(r["n"]), with_ci(r, "selection_rate"),
                                with_ci(r, "TPR"), with_ci(r, "FPR"),
                                with_ci(r, "FNR"), with_ci(r, "PPV")])
    metrics_table = md_table(
        ["Model", "Group", "n", "Selection rate", "TPR", "FPR", "FNR", "PPV"], metric_rows)

    diff_rows = []
    for name, title in MODELS.items():
        s = load_results(name)[1]
        diff_rows.append([title, f3(s["equalized_odds_difference"]), f3(s["FPR_diff"]),
                          f3(s["TPR_diff"]), f3(s["PPV_diff"]), f3(s["selection_rate_diff"]),
                          f3(acc[name][0]), f3(acc[name][1])])
    diff_table = md_table(
        ["Model", "Equalized-odds diff.", "FPR gap", "TPR gap", "PPV gap",
         "Selection-rate gap", "Accuracy", "Balanced accuracy"], diff_rows)

    lc_rows = []
    for name, title in MODELS.items():
        for label in ["high risk", "low risk"]:
            cells = []
            for g in cfg.GROUPS:
                r = label_cal.query("model == @name and label == @label and group == @g").iloc[0]
                cells.append(f"{r.observed_rate:.3f} (n={int(r.n)})")
            lc_rows.append([title, label, *cells])
    label_cal_table = md_table(["Model", "Label", f"{AA}", f"{C}"], lc_rows)

    # --- Fill the template ---
    values = {
        "version": mv.version, "run_id": mv.run_id, "date": date.today().isoformat(),
        "sha": hashlib.sha256(cfg.RAW_CSV.read_bytes()).hexdigest(),
        "n_total": n_of("full"), "n_train": n_of("train"), "n_test": n_of("test"),
        "data_table": data_table, "metrics_table": metrics_table,
        "diff_table": diff_table, "label_cal_table": label_cal_table,
        "thresholds": rules_text,
        "vendor_fpr_aa": f3(vt.loc[AA, "FPR"]), "vendor_fpr_c": f3(vt.loc[C, "FPR"]),
        "vendor_eod": f3(vs["equalized_odds_difference"]),
        "lr_fpr_aa": f3(lt.loc[AA, "FPR"]), "lr_fpr_c": f3(lt.loc[C, "FPR"]),
        "lr_ppv_aa": f3(lt.loc[AA, "PPV"]), "lr_ppv_c": f3(lt.loc[C, "PPV"]),
        "vendor_gap": f3(cal["vendor_between_group_gap"]),
        "lr_gap": f3(cal["logreg_between_group_gap"]),
        "ece_aa": f3(cal["logreg_ece"][AA]), "ece_c": f3(cal["logreg_ece"][C]),
        "base_aa": f3(lt.loc[AA, "base_rate"]), "base_c": f3(lt.loc[C, "base_rate"]),
        "eod_before": f3(ls["equalized_odds_difference"]),
        "eod_after": f3(ts["equalized_odds_difference"]),
        "ppv_diff_before": f3(ls["PPV_diff"]), "ppv_diff_after": f3(ts["PPV_diff"]),
        "sel_aa_before": f3(lt.loc[AA, "selection_rate"]),
        "sel_aa_after": f3(tt.loc[AA, "selection_rate"]),
        "sel_c_before": f3(lt.loc[C, "selection_rate"]),
        "sel_c_after": f3(tt.loc[C, "selection_rate"]),
        "fpr_c_before": f3(lt.loc[C, "FPR"]), "fpr_c_after": f3(tt.loc[C, "FPR"]),
        "acc_before": f3(acc["logreg"][0]), "acc_after": f3(acc[TO_NAME][0]),
        "bacc_before": f3(acc["logreg"][1]), "bacc_after": f3(acc[TO_NAME][1]),
        "acc_drop": f"{(acc['logreg'][0] - acc[TO_NAME][0]) * 100:.1f}",
        "to_ppv_aa": f3(tt.loc[AA, "PPV"]), "to_ppv_c": f3(tt.loc[C, "PPV"]),
        "p_ignore_aa": f"{p_ignore.get(AA, 0.0):.0%}",
    }
    template = Template(TEMPLATE_PATH.read_text(encoding="utf-8"))
    card = template.substitute(values)          # fails loudly if a placeholder is missing
    CARD_PATH.write_text(card, encoding="utf-8")
    print(f"Model card written to {CARD_PATH}")

    # --- Log to MLflow with the champion version ---
    client.log_artifact(mv.run_id, str(CARD_PATH), artifact_path="model_card")
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "model_card",
                                 "model_card/MODEL_CARD.md (run artifacts)")
    client.update_model_version(
        REGISTERED_MODEL, mv.version,
        description=(f"LR + ThresholdOptimizer (equalized odds). "
                     f"EOD {values['eod_after']} (gate <= {cfg.EOD_GATE}), "
                     f"PPV gap {values['ppv_diff_after']}, accuracy {values['acc_after']}. "
                     f"See model_card/MODEL_CARD.md in the run artifacts."),
    )
    print(f"Logged model card to MLflow run {mv.run_id} (v{mv.version})")


if __name__ == "__main__":
    main()
