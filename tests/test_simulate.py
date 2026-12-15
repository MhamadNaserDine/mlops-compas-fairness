"""Traffic simulator (Course 8): each phase creates the intended kind of drift."""
import numpy as np
import pandas as pd
import pytest
from conftest import needs_split

from compas_fairness import config as cfg
from compas_fairness import simulate

AA, C = cfg.GROUPS


@pytest.fixture(scope="module")
def pool():
    if not cfg.TEST_CSV.exists():
        pytest.skip("test split missing: run the pipeline first")
    return pd.read_csv(cfg.TEST_CSV)


def _phase(pool, name, n=4000):
    return simulate.sample_phase(pool, name, n, np.random.default_rng(0))


def _base_rate(df, group=None):
    d = df if group is None else df[df[cfg.SENSITIVE] == group]
    return d[cfg.TARGET].mean()


@needs_split
def test_covariate_phase_moves_inputs_only(pool):
    normal, cov = _phase(pool, "normal"), _phase(pool, "covariate")
    assert cov["age"].mean() < normal["age"].mean() - 4               # P(X) moved
    young = lambda d: d[d["age"] < 25][cfg.TARGET].mean()           # noqa: E731
    assert abs(young(cov) - young(normal)) < 0.05                     # P(Y|X) unchanged


@needs_split
def test_prior_phase_raises_the_base_rate(pool):
    assert _base_rate(_phase(pool, "prior")) > _base_rate(_phase(pool, "normal")) + 0.15


@needs_split
def test_concept_phase_changes_outcomes_not_inputs(pool):
    normal, concept = _phase(pool, "normal"), _phase(pool, "concept")
    assert abs(concept["age"].mean() - normal["age"].mean()) < 0.5   # same inputs
    assert _base_rate(concept, AA) < _base_rate(normal, AA) - 0.15    # P(Y|X) moved for AA
    assert abs(_base_rate(concept, C) - _base_rate(normal, C)) < 0.03  # not for Caucasian


class FakeApi:
    """Records what the simulator sends; returns request_ids like the real API."""

    def __init__(self):
        self.next_id, self.predicted, self.feedback_calls, self.events = 0, 0, [], []

    def post(self, path, payload):
        if path == "/api/predict-batch":
            results = []
            for _ in payload["rows"]:
                results.append({"request_id": f"id{self.next_id:08d}"})
                self.next_id += 1
            self.predicted += len(results)
            self.events.append("predict")
            return {"results": results}
        self.feedback_calls.append(len(payload["items"]))
        self.events.append("feedback")
        return {"joined": len(payload["items"])}

    def get(self, path):
        if path == "/api/drift":
            return {"signals": {}}
        return {"models": {"champion": {"equalized_odds_difference": None, "passes_gate": None}}}


@needs_split
def test_run_sends_everything_and_delivers_all_outcomes_late(pool):
    api = FakeApi()
    out = simulate.run(api, pool, ["normal", "concept"], per_phase=100, batch=10,
                       label_delay=3, interval=0, log=lambda *_: None)
    assert out == {"sent": 200, "labels": 200}
    assert api.predicted == 200
    assert sum(api.feedback_calls) == 200
    # label delay: the first outcomes arrive only after 3 prediction batches,
    # and 3 batches of outcomes are still due when the last prediction is sent
    assert api.events[:4] == ["predict"] * 4 and api.events[4] == "feedback"
    assert api.events[-3:] == ["feedback"] * 3


@needs_split
def test_label_rate_drops_some_outcomes(pool):
    api = FakeApi()
    out = simulate.run(api, pool, ["normal"], per_phase=400, batch=20, label_delay=2,
                       label_rate=0.5, interval=0, log=lambda *_: None)
    assert 150 < out["labels"] < 250
