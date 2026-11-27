"""Per-group fairness metrics (Fairlearn MetricFrame) + bootstrap CIs.

Shared by every model we audit: vendor score, own logistic regression,
ThresholdOptimizer. Always called on the TEST split.
"""
from functools import partial

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import precision_score

from compas_fairness import config as cfg


def base_rate(y_true, y_pred):
    """p = P(Y=1) in the group (y_pred unused, needed for MetricFrame)."""
    return float(np.mean(y_true))


# Metrics computed per group by MetricFrame (lecture notation)
METRICS = {
    "n": count,
    "base_rate": base_rate,
    "selection_rate": selection_rate,
    "TPR": true_positive_rate,
    "FPR": false_positive_rate,
    "FNR": false_negative_rate,
    "PPV": partial(precision_score, zero_division=0),
}

# Rates that get a bootstrap confidence interval
CI_METRICS = ["selection_rate", "TPR", "FPR", "FNR", "PPV"]


def metric_frame(y_true, y_pred, sensitive) -> MetricFrame:
    """Fairlearn MetricFrame with all our metrics, per group."""
    return MetricFrame(
        metrics=METRICS,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )


def _rates(yt: np.ndarray, yp: np.ndarray) -> dict:
    """Fast numpy version of the rates (used inside the bootstrap loop)."""
    tp = np.sum((yt == 1) & (yp == 1))
    fp = np.sum((yt == 0) & (yp == 1))
    tn = np.sum((yt == 0) & (yp == 0))
    fn = np.sum((yt == 1) & (yp == 0))
    safe = lambda a, b: a / b if b > 0 else np.nan
    return {
        "selection_rate": np.mean(yp),
        "TPR": safe(tp, tp + fn),
        "FPR": safe(fp, fp + tn),
        "FNR": safe(fn, fn + tp),
        "PPV": safe(tp, tp + fp),
    }


def bootstrap_ci(y_true, y_pred, sensitive, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = cfg.SEED) -> pd.DataFrame:
    """95% percentile bootstrap CI per group, resampling within each group."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, sensitive = map(np.asarray, (y_true, y_pred, sensitive))
    rows = []
    for g in np.unique(sensitive):
        idx = np.where(sensitive == g)[0]
        yt, yp = y_true[idx], y_pred[idx]
        samples = {m: [] for m in CI_METRICS}
        for _ in range(n_boot):
            s = rng.integers(0, len(idx), len(idx))
            r = _rates(yt[s], yp[s])
            for m in CI_METRICS:
                samples[m].append(r[m])
        row = {"group": g}
        for m in CI_METRICS:
            lo, hi = np.nanpercentile(samples[m], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def audit(y_true, y_pred, sensitive, model_name: str, n_boot: int = 1000):
    """Full audit of one model on the test split.

    Returns
    -------
    table : per-group DataFrame (metrics + 95% CIs)
    summary : dict with between-group differences and equalized-odds difference
    """
    mf = metric_frame(y_true, y_pred, sensitive)
    table = mf.by_group.copy()
    table.index.name = "group"
    table = table.join(bootstrap_ci(y_true, y_pred, sensitive, n_boot=n_boot))
    table.insert(0, "model", model_name)

    diff = mf.difference()
    summary = {
        "model": model_name,
        "selection_rate_diff": float(diff["selection_rate"]),
        "TPR_diff": float(diff["TPR"]),
        "FPR_diff": float(diff["FPR"]),
        "FNR_diff": float(diff["FNR"]),
        "PPV_diff": float(diff["PPV"]),
        "equalized_odds_difference": float(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
        ),
    }
    return table.reset_index(), summary
