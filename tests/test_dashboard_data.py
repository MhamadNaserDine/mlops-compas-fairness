"""Data served to the dashboard."""
from types import SimpleNamespace

import pytest
from conftest import needs_split

from compas_fairness import config as cfg
from compas_fairness import dashboard_data as dd


def test_overall_accuracy_on_a_toy_set():
    preds = {"y": [1, 0, 1, 0], "proba": [0.9, 0.1, 0.4, 0.6], "decile": [9, 2, 6, 6], "champion": [1, 0, 1, 0]}
    acc = dd.overall_accuracy(preds)
    assert acc["logreg_threshold_optimizer"]["accuracy"] == 1.0
    assert acc["logreg"]["accuracy"] == 0.5
    assert acc["vendor_decile_ge5"]["accuracy"] == 0.75
    assert acc["logreg"]["balanced_accuracy"] == 0.5


def test_decision_rules_are_plain_numbers():
    op = lambda t: SimpleNamespace(threshold=t)  # noqa: E731
    rule = {
        "p_ignore": 0.25, "prediction_constant": 0.35,
        "p0": 0.3, "operation0": op(0.50), "p1": 0.7, "operation1": op(0.48),
    }
    fair = SimpleNamespace(interpolated_thresholder_=SimpleNamespace(interpolation_dict={"A": rule}))
    rules = dd.decision_rules(fair)
    assert rules["A"]["p_ignore"] == 0.25
    assert [c["threshold"] for c in rules["A"]["cutoffs"]] == [0.50, 0.48]


@needs_split
def test_sample_defendants_has_model_inputs_and_outcome():
    rows = dd.sample_defendants(10)
    assert len(rows) == 10
    assert set(rows[0]) == set(dd.FEATURES + [cfg.SENSITIVE, cfg.TARGET])
    assert rows == dd.sample_defendants(10)                 # fixed seed


@pytest.mark.parametrize("n", [1, 25])
@needs_split
def test_sample_size(n):
    assert len(dd.sample_defendants(n)) == n
