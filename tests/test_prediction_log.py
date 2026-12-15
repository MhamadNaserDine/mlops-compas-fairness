"""Prediction log and delayed labels (Course 8) with live per-group fairness (Course 10)."""
import json

import pandas as pd
import pytest

pytest.importorskip("prometheus_client")
from compas_fairness import prediction_log as pl  # noqa: E402

AA, C = "African-American", "Caucasian"
VERSIONS = {"champion": "4", "challenger": "3"}


def _scored(rows):
    cols = ["age", "priors_count", "c_charge_degree", "race",
            "logreg_probability", "challenger_high_risk", "champion_high_risk"]
    return pd.DataFrame(rows, columns=cols)


def test_each_prediction_is_logged_with_a_unique_request_id(tmp_path):
    log = pl.PredictionLog(tmp_path)
    ids = log.log_predictions(_scored([(32, 2, "F", C, 0.459, False, True),
                                       (55, 0, "M", AA, 0.211, False, False)]), VERSIONS)
    assert len(set(ids)) == 2
    lines = [json.loads(x) for x in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [x["request_id"] for x in lines] == ids
    assert lines[0]["champion_version"] == "4" and lines[0]["race"] == C


def test_feedback_joins_once_and_rejects_unknown_ids(tmp_path):
    log = pl.PredictionLog(tmp_path)
    [rid] = log.log_predictions(_scored([(32, 2, "F", C, 0.459, False, True)]), VERSIONS)
    assert log.add_feedback(rid, 1) is True
    assert log.add_feedback(rid, 1) is False            # already labelled
    assert log.add_feedback("not-a-real-id", 0) is False
    perf = log.performance()
    assert (perf["predictions_logged"], perf["labels_received"], perf["label_coverage"]) == (1, 1, 1.0)


def test_small_groups_are_not_reported(tmp_path):
    log = pl.PredictionLog(tmp_path)
    for rid in log.log_predictions(_scored([(30, 1, "F", AA, 0.6, True, True)] * 10), VERSIONS):
        log.add_feedback(rid, 1)
    champ = log.performance()["models"]["champion"]
    assert champ["groups"][AA]["status"].startswith("waiting")
    assert champ["equalized_odds_difference"] is None


def _labelled_traffic(log, group, n, tpr, fpr, alias_col="champion_high_risk"):
    """n/2 re-offenders flagged at rate tpr, n/2 non-re-offenders flagged at rate fpr."""
    half = n // 2
    rows, outcomes = [], []
    for i in range(half):
        rows.append((30, 1, "F", group, 0.5, i < tpr * half, i < tpr * half))
        outcomes.append(1)
    for i in range(half):
        rows.append((30, 1, "F", group, 0.5, i < fpr * half, i < fpr * half))
        outcomes.append(0)
    for rid, y in zip(log.log_predictions(_scored(rows), VERSIONS), outcomes):
        log.add_feedback(rid, y)


def test_live_rates_and_equalized_odds_difference(tmp_path):
    log = pl.PredictionLog(tmp_path)
    _labelled_traffic(log, AA, 200, tpr=0.70, fpr=0.40)
    _labelled_traffic(log, C, 200, tpr=0.60, fpr=0.20)
    champ = log.performance()["models"]["champion"]
    assert champ["groups"][AA]["fpr"]["value"] == pytest.approx(0.40)
    assert champ["groups"][C]["tpr"]["value"] == pytest.approx(0.60)
    lo, hi = champ["groups"][AA]["fpr"]["ci95"]
    assert lo < 0.40 < hi                                   # interval around the estimate
    assert champ["equalized_odds_difference"] == pytest.approx(0.20)   # max(0.10, 0.20)
    assert champ["passes_gate"] is False


def test_join_survives_a_restart(tmp_path):
    log = pl.PredictionLog(tmp_path)
    ids = log.log_predictions(_scored([(32, 2, "F", C, 0.459, False, True)] * 3), VERSIONS)
    log.add_feedback(ids[0], 1)
    reopened = pl.PredictionLog(tmp_path)                    # e.g. after the API restarts
    assert reopened.performance()["labels_received"] == 1
    assert reopened.add_feedback(ids[1], 0) is True         # still pending, can be joined
    assert reopened.add_feedback(ids[0], 0) is False        # was already labelled before
