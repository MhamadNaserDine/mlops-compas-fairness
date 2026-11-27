"""Per-group metrics (Fairlearn MetricFrame) and bootstrap confidence intervals."""
import numpy as np
import pytest

pytest.importorskip("fairlearn")
from compas_fairness.metrics import audit, bootstrap_ci  # noqa: E402

Y_TRUE = [1, 0, 0, 1, 1, 0, 0, 1]
Y_PRED = [1, 1, 0, 0, 1, 0, 0, 1]
GROUP = ["A"] * 4 + ["B"] * 4


def test_audit_on_a_hand_checked_example():
    table, summary = audit(Y_TRUE, Y_PRED, GROUP, "toy", n_boot=200)
    a = table.set_index("group").loc["A"]
    b = table.set_index("group").loc["B"]
    assert a["n"] == 4 and b["n"] == 4
    assert (a["TPR"], a["FPR"], a["FNR"], a["PPV"]) == (0.5, 0.5, 0.5, 0.5)
    assert (b["TPR"], b["FPR"], b["FNR"], b["PPV"]) == (1.0, 0.0, 0.0, 1.0)
    assert summary["equalized_odds_difference"] == pytest.approx(0.5)
    assert summary["selection_rate_diff"] == pytest.approx(0.0)


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    pred = np.where(rng.random(600) < 0.8, y, 1 - y)
    group = np.where(rng.random(600) < 0.5, "A", "B")
    ci1 = bootstrap_ci(y, pred, group, n_boot=300)
    ci2 = bootstrap_ci(y, pred, group, n_boot=300)
    assert ci1.equals(ci2)                                # fixed seed
    for g in ["A", "B"]:
        m = group == g
        fpr = ((pred == 1) & (y == 0) & m).sum() / ((y == 0) & m).sum()
        assert ci1.loc[g, "FPR_ci_low"] <= fpr <= ci1.loc[g, "FPR_ci_high"]
