"""The project's findings, checked on the saved results (reports/tables).

These tests encode the report's answers: if a change to the code breaks one of them,
the conclusions in the report and the model card would no longer be true.
"""
import json

import pandas as pd
import pytest

from compas_fairness import config as cfg

AA, C = cfg.GROUPS
MODELS = ["vendor_decile_ge5", "logreg", "logreg_threshold_optimizer"]


def table(name):
    return pd.read_csv(cfg.TABLES_DIR / f"{name}_by_group.csv").set_index("group")


def summary(name):
    return json.loads((cfg.TABLES_DIR / f"{name}_summary.json").read_text())


def test_base_rates_differ_between_groups():
    d = pd.read_csv(cfg.TABLES_DIR / "data_summary.csv").query("split == 'test'").set_index("group")
    assert d.loc[AA, "base_rate"] - d.loc[C, "base_rate"] > 0.10


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("group", [AA, C])
def test_chouldechova_identity_holds(model, group):
    """FPR = p/(1-p) * (1-PPV)/PPV * (1-FNR), exactly, for every model and group."""
    r = table(model).loc[group]
    p = r["base_rate"]
    expected = p / (1 - p) * (1 - r["PPV"]) / r["PPV"] * (1 - r["FNR"])
    assert r["FPR"] == pytest.approx(expected, abs=1e-9)


def test_propublica_claim_fpr_gap():
    t = table("vendor_decile_ge5")
    assert t.loc[AA, "FPR"] / t.loc[C, "FPR"] > 1.5


def test_northpointe_claim_label_is_roughly_calibrated():
    assert summary("vendor_decile_ge5")["PPV_diff"] < 0.05


def test_champion_passes_the_fairness_gate():
    assert summary("logreg_threshold_optimizer")["equalized_odds_difference"] <= cfg.EOD_GATE


def test_unmitigated_models_fail_the_fairness_gate():
    for model in ["vendor_decile_ge5", "logreg"]:
        assert summary(model)["equalized_odds_difference"] > cfg.EOD_GATE


def test_mitigation_costs_calibration():
    """The impossibility result in practice: equal error rates widen the PPV gap."""
    assert summary("logreg_threshold_optimizer")["PPV_diff"] > summary("logreg")["PPV_diff"] + 0.05
