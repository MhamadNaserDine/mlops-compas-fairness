"""Drift detection (Course 8): PSI and KS D, production window vs reference.

Reference: the test split scored by the models (inputs, score, champion decision).
Window:    the last WINDOW defendants scored in production (sliding).

PSI  = sum_i (a_i - e_i) * ln(a_i / e_i)   e = reference shares, a = window shares
       rules of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 act
KS D = largest vertical gap between the two cumulative distributions (0 = same, 1 = disjoint)
       alert on the size of D, not on a p-value (huge samples make everything "significant").
"""
from collections import deque

import numpy as np
import pandas as pd
from prometheus_client import Gauge

from compas_fairness import config as cfg

EPS = 1e-4            # replaces empty bins, so ln(a / e) is defined
WINDOW = 500          # sliding window: larger = smoother but later
MIN_WINDOW = 100      # below this the window is too small: publish nothing
PSI_WATCH, PSI_ACT = 0.10, 0.25

SCORE_BINS = np.linspace(0.0, 1.0, 11)                          # 10 bins of width 0.1
AGE_BINS = np.array([18, 21, 25, 30, 35, 40, 45, 50, 60, 70, 101])
PRIORS_BINS = np.array([0, 1, 2, 3, 5, 8, 12, 41])               # 0,1,2,3-4,5-7,8-11,12+

# name: (column, numeric bins, categories, also compute KS D?)
SIGNALS = {
    "score": ("logreg_probability", SCORE_BINS, None, True),
    "age": ("age", AGE_BINS, None, True),
    "priors_count": ("priors_count", PRIORS_BINS, None, True),
    "charge": ("c_charge_degree", None, ["F", "M"], False),
    "group_mix": (cfg.SENSITIVE, None, cfg.GROUPS, False),
    "decision": ("champion_high_risk", None, [True, False], False),
}
COLUMNS = sorted({col for col, *_ in SIGNALS.values()})

DRIFT_PSI = Gauge("drift_psi", "PSI, production window vs reference (Course 8)", ["signal"])
DRIFT_KS = Gauge("drift_ks_d", "Kolmogorov-Smirnov D, production window vs reference", ["signal"])
WINDOW_SIZE = Gauge("drift_window_size", "Defendants currently in the drift window")


def shares(values, bins=None, categories=None) -> np.ndarray:
    """Share of the values in each bin (numeric) or in each category."""
    if categories is not None:
        v = pd.Series(list(values))
        return np.array([(v == c).mean() for c in categories], dtype=float)
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=bins)
    return counts / max(counts.sum(), 1)


def psi(expected, actual) -> float:
    """Population Stability Index between two share vectors."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_d(reference, current) -> float:
    """Kolmogorov-Smirnov statistic D: max |F_ref(x) - F_cur(x)| over all x."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    grid = np.concatenate([ref, cur])
    f_ref = np.searchsorted(ref, grid, side="right") / len(ref)
    f_cur = np.searchsorted(cur, grid, side="right") / len(cur)
    return float(np.max(np.abs(f_ref - f_cur)))


def level(value: float) -> str:
    return "act" if value > PSI_ACT else "watch" if value > PSI_WATCH else "stable"


def reference_frame(test_predictions: dict) -> pd.DataFrame:
    """Test split + model outputs, in the same row order as dashboard_data.test_predictions."""
    test = pd.read_csv(cfg.TEST_CSV)
    ref = test[["age", "priors_count", "c_charge_degree", cfg.SENSITIVE]].copy()
    ref["logreg_probability"] = test_predictions["proba"]
    ref["champion_high_risk"] = [bool(c) for c in test_predictions["champion"]]
    return ref


class DriftMonitor:
    """Keeps the production window and publishes drift_psi / drift_ks_d gauges."""

    def __init__(self, reference: pd.DataFrame, window: int = WINDOW, min_window: int = MIN_WINDOW):
        self.reference = reference
        self.window: deque = deque(maxlen=window)
        self.min_window = min_window
        self.ref_shares = {name: shares(reference[col], bins, cats)
                           for name, (col, bins, cats, _) in SIGNALS.items()}
        self.last: dict = {}
        WINDOW_SIZE.set(0)

    def update(self, scored: pd.DataFrame) -> dict | None:
        """Add newly scored defendants to the window, then recompute every signal."""
        self.window.extend(scored[COLUMNS].to_dict("records"))
        WINDOW_SIZE.set(len(self.window))
        if len(self.window) < self.min_window:
            return None
        cur = pd.DataFrame(list(self.window))
        report = {}
        for name, (col, bins, cats, with_ks) in SIGNALS.items():
            value = psi(self.ref_shares[name], shares(cur[col], bins, cats))
            DRIFT_PSI.labels(name).set(value)
            report[name] = {"psi": round(value, 4), "level": level(value)}
            if with_ks:
                d = ks_d(self.reference[col], cur[col])
                DRIFT_KS.labels(name).set(d)
                report[name]["ks_d"] = round(d, 4)
        self.last = report
        return report

    def status(self) -> dict:
        return {
            "reference": "test split scored by the models",
            "reference_size": len(self.reference),
            "window_size": len(self.window),
            "window_max": self.window.maxlen,
            "min_window": self.min_window,
            "thresholds": {"psi_watch": PSI_WATCH, "psi_act": PSI_ACT},
            "signals": self.last,
        }
