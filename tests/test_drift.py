"""Drift detection (Course 8): PSI, KS D and the sliding window."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("prometheus_client")
from compas_fairness import drift  # noqa: E402

AA, C = "African-American", "Caucasian"


def test_psi_matches_the_course_worked_example():
    """Course 8 slide: Bread / Rice / Dessert, 0.50/0.30/0.20 -> 0.30/0.30/0.40, PSI 0.241."""
    assert drift.psi([0.5, 0.3, 0.2], [0.3, 0.3, 0.4]) == pytest.approx(0.241, abs=0.001)
    assert drift.level(0.241) == "watch"


def test_psi_is_zero_for_identical_shares_and_handles_empty_bins():
    assert drift.psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)
    assert np.isfinite(drift.psi([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]))     # epsilon, no ln(0)


def test_ks_d_bounds():
    x = np.arange(100)
    assert drift.ks_d(x, x) == pytest.approx(0.0)
    assert drift.ks_d(x, x + 1000) == pytest.approx(1.0)                 # no overlap


def _population(n, seed, age_shift=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(20, 60, n) + age_shift,
        "priors_count": rng.poisson(2, n),
        "c_charge_degree": rng.choice(["F", "M"], n, p=[0.65, 0.35]),
        "race": rng.choice([AA, C], n, p=[0.6, 0.4]),
        "logreg_probability": rng.beta(2, 2, n),
        "champion_high_risk": rng.random(n) < 0.47,
    })


def test_no_drift_score_before_the_window_is_large_enough():
    monitor = drift.DriftMonitor(_population(1500, 0), window=500, min_window=100)
    assert monitor.update(_population(50, 1)) is None
    assert monitor.status()["window_size"] == 50


def test_same_population_is_stable_and_older_population_drifts():
    reference = _population(1500, 0)
    same = drift.DriftMonitor(reference).update(_population(500, 1))
    assert all(s["psi"] < drift.PSI_WATCH for s in same.values())

    older = drift.DriftMonitor(reference).update(_population(500, 2, age_shift=15))
    assert older["age"]["level"] == "act" and older["age"]["ks_d"] > 0.25
    assert older["group_mix"]["level"] == "stable"                     # only age moved


def test_window_slides():
    monitor = drift.DriftMonitor(_population(1500, 0), window=200, min_window=100)
    monitor.update(_population(150, 1))
    monitor.update(_population(150, 2))
    assert monitor.status()["window_size"] == 200
