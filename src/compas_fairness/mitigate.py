"""Step f: ThresholdOptimizer (equalized odds) on our own logistic regression,
then re-check error rates, calibration of the label, and share labelled high risk.

Fit on TRAIN, evaluated on TEST. Data source: ProPublica compas-analysis (2016).
"""
import json

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from compas_fairness import config as cfg
from compas_fairness.calibration import GRAY, GROUP_STYLE, wilson_ci
from compas_fairness.metrics import audit
from compas_fairness.train_logreg import DECISION_THRESHOLD, MODEL_PATH, load_split
from compas_fairness.vendor_audit import vendor_predict

MODEL_NAME = "logreg_threshold_optimizer"
TO_PATH = cfg.MODELS_DIR / "logreg_threshold_optimizer.joblib"
MODEL_LABELS = {
    "vendor_decile_ge5": "Vendor\n(decile >= 5)",
    "logreg": "Own LR\n(one cut-off 0.5)",
    MODEL_NAME: "Own LR +\nThresholdOptimizer",
}


def fit_threshold_optimizer(model, X_train, y_train, A_train) -> ThresholdOptimizer:
    """Lecture code: post-processing with an equalized-odds constraint."""
    fair = ThresholdOptimizer(
        estimator=model,
        prefit=True,
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        predict_method="predict_proba",
    )
    fair.fit(X_train, y_train, sensitive_features=A_train)
    return fair


def describe_thresholds(fair: ThresholdOptimizer):
    print("Decision rule per group learned by ThresholdOptimizer:")
    try:
        for g, rule in fair.interpolated_thresholder_.interpolation_dict.items():
            print(f"  {g}: {rule}")
    except AttributeError:
        print(f"  {fair.interpolated_thresholder_}")
    print("  (read as: with probability p0 apply operation0, otherwise operation1)\n")


def label_calibration(y_true, y_pred, groups, model_name: str) -> pd.DataFrame:
    """Observed recidivism rate among people labelled high / low risk, per group."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    rows = []
    for g in cfg.GROUPS:
        for label, name in ((1, "high risk"), (0, "low risk")):
            m = (groups == g) & (y_pred == label)
            n, k = int(m.sum()), int(y_true[m].sum())
            lo, hi = wilson_ci(k, n)
            rows.append({"model": model_name, "group": g, "label": name, "n": n,
                         "observed_rate": k / n if n else np.nan,
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def plot_rates_before_after(both: pd.DataFrame, path):
    """Selection rate, FPR, TPR per group: before vs after ThresholdOptimizer."""
    panels = [("selection_rate", "Share labelled high risk"),
              ("FPR", "False positive rate (FPR)"),
              ("TPR", "True positive rate (TPR)")]
    models = ["logreg", MODEL_NAME]
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for i, g in enumerate(cfg.GROUPS):
            d = both[both["group"] == g].set_index("model").loc[models]
            vals = d[metric].to_numpy()
            lo, hi = d[f"{metric}_ci_low"].to_numpy(), d[f"{metric}_ci_high"].to_numpy()
            x = np.arange(len(models)) + (i - 0.5) * w
            ax.bar(x, vals, width=w * 0.92, color=GROUP_STYLE[g]["color"],
                   label=f"{g} (n={int(d['n'].iloc[0])})")
            ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none",
                        ecolor="#333333", elinewidth=1, capsize=3)
            for xi, v, h in zip(x, vals, hi):
                ax.text(xi, h + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Own logistic regression before vs after ThresholdOptimizer "
                 "(equalized odds), test split, 95% bootstrap CI", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_label_calibration(lc: pd.DataFrame, path):
    """Observed recidivism among labelled high / low risk, per group, per model."""
    models = list(MODEL_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, label in zip(axes, ["high risk", "low risk"]):
        for i, g in enumerate(cfg.GROUPS):
            d = lc[(lc["group"] == g) & (lc["label"] == label)].set_index("model").loc[models]
            x = np.arange(len(models)) + (i - 0.5) * 0.18
            y = d["observed_rate"].to_numpy()
            ax.errorbar(x, y, yerr=[y - d["ci_low"], d["ci_high"] - y], fmt=GROUP_STYLE[g]["marker"],
                        color=GROUP_STYLE[g]["color"], markersize=8, elinewidth=1.2, capsize=3,
                        markeredgecolor="white", markeredgewidth=1.2, label=g)
            for xi, yi, n in zip(x, y, d["n"]):
                ax.text(xi + (i - 0.5) * 0.22, yi, f"n={n}", fontsize=7, color=GRAY,
                        ha="right" if i == 0 else "left", va="center")
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(f"Among people labelled {label.upper()}", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Observed two-year recidivism rate")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Calibration of the label: does 'high risk' mean the same in both groups? "
                 "(test split, 95% Wilson CI)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def main():
    X_train, y_train, A_train = load_split(cfg.TRAIN_CSV)
    X_test, y_test, A_test = load_split(cfg.TEST_CSV)
    test_df = pd.read_csv(cfg.TEST_CSV)

    # 1. Fit ThresholdOptimizer on top of the already-trained LR (TRAIN split)
    model = joblib.load(MODEL_PATH)
    fair = fit_threshold_optimizer(model, X_train, y_train, A_train)
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fair, TO_PATH)
    print(f"ThresholdOptimizer saved to {TO_PATH}\n")
    describe_thresholds(fair)

    # 2. Predictions on TEST: before (one cut-off) and after (group-specific)
    y_before = (model.predict_proba(X_test)[:, 1] >= DECISION_THRESHOLD).astype(int)
    y_after = np.asarray(
        fair.predict(X_test, sensitive_features=A_test, random_state=cfg.SEED)
    ).astype(int)

    # 3. Same audit as for the other models
    t_before, s_before = audit(y_test, y_before, A_test, "logreg")
    t_after, s_after = audit(y_test, y_after, A_test, MODEL_NAME)
    for t in (t_before, t_after):
        t["n"] = t["n"].astype(int)
    for s, y_hat in ((s_before, y_before), (s_after, y_after)):
        s["accuracy"] = float(accuracy_score(y_test, y_hat))
        s["balanced_accuracy"] = float(balanced_accuracy_score(y_test, y_hat))

    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    t_after.to_csv(cfg.TABLES_DIR / f"{MODEL_NAME}_by_group.csv", index=False)
    with open(cfg.TABLES_DIR / f"{MODEL_NAME}_summary.json", "w") as f:
        json.dump(s_after, f, indent=2)

    both = pd.concat([t_before, t_after], ignore_index=True)
    both.to_csv(cfg.TABLES_DIR / "mitigation_before_after.csv", index=False)
    cols = ["model", "group", "n", "selection_rate", "TPR", "FPR", "FNR", "PPV"]
    print(f"Per-group metrics, TEST split (n = {len(y_test)}):")
    print(both[cols].round(3).to_string(index=False))

    print("\nBefore vs after:")
    print(f"  {'':<27}{'before':>9}{'after':>9}")
    for k in ["equalized_odds_difference", "FPR_diff", "TPR_diff", "PPV_diff",
              "selection_rate_diff", "accuracy", "balanced_accuracy"]:
        print(f"  {k:<27}{s_before[k]:>9.3f}{s_after[k]:>9.3f}")

    # 4. Calibration of the label, for all three models
    lc = pd.concat([
        label_calibration(test_df[cfg.TARGET], vendor_predict(test_df),
                          test_df[cfg.SENSITIVE], "vendor_decile_ge5"),
        label_calibration(y_test, y_before, A_test, "logreg"),
        label_calibration(y_test, y_after, A_test, MODEL_NAME),
    ], ignore_index=True)
    lc.to_csv(cfg.TABLES_DIR / "label_calibration.csv", index=False)
    print("\nObserved recidivism rate among people with each label (TEST):")
    wide = lc.pivot_table(index=["model", "label"], columns="group",
                          values=["observed_rate", "n"], sort=False)
    wide.columns = [f"{m}_{g}" for m, g in wide.columns]
    print(wide.round(3).to_string())

    # 5. Figures for report question 2
    plot_rates_before_after(both, cfg.FIGURES_DIR / "mitigation_rates_before_after.png")
    plot_label_calibration(lc, cfg.FIGURES_DIR / "label_calibration.png")


if __name__ == "__main__":
    main()
