"""Rollback / promotion of @champion (Course 7 + 8), on a fake in-memory registry."""
from types import SimpleNamespace as NS

import pytest

from compas_fairness import promote as pm

LR, TO = "logreg", pm.TO_NAME


class FakeRegistry:
    """Just the MlflowClient methods the command uses."""

    def __init__(self, versions, champion, challenger):
        # versions: {number: (run_name, eod)}
        self.versions = {n: NS(version=str(n), run_id=f"run{n}", tags={
            "equalized_odds_difference": f"{eod:.4f}",
            "fairness_gate": f"EOD <= 0.1: {'pass' if eod <= 0.10 else 'fail'}"}) for n, (_, eod) in versions.items()}
        self.runs = {f"run{n}": name for n, (name, _) in versions.items()}
        self.model = NS(aliases={"champion": str(champion), "challenger": str(challenger)}, tags={})

    def get_registered_model(self, name):
        return self.model

    def search_model_versions(self, query):
        return list(self.versions.values())

    def get_run(self, run_id):
        return NS(info=NS(run_name=self.runs[run_id]))

    def set_registered_model_alias(self, name, alias, version):
        self.model.aliases[alias] = str(version)

    def set_registered_model_tag(self, name, key, value):
        self.model.tags[key] = value

    def set_model_version_tag(self, name, version, key, value):
        self.versions[int(version)].tags[key] = value


def two_pipeline_runs():
    """Like the laptop after two pipeline runs: v1/v3 plain LR (fail), v2/v4 ThresholdOptimizer (pass)."""
    return FakeRegistry({1: (LR, 0.212), 2: (TO, 0.010), 3: (LR, 0.212), 4: (TO, 0.012)}, champion=4, challenger=3)


def test_status_lists_aliases_eod_and_gate():
    rows = pm.versions_table(two_pipeline_runs())
    assert [r["version"] for r in rows] == [4, 3, 2, 1]
    assert rows[0]["aliases"] == ["champion"] and rows[1]["aliases"] == ["challenger"]
    assert rows[0]["gate"] == "pass" and rows[1]["gate"] == "fail"


def test_rollback_goes_to_the_previous_passing_version_and_is_recorded():
    reg = two_pipeline_runs()
    move = pm.rollback(reg, reason="FairnessGateBreached in production")
    assert (move["from"], move["to"]) == (4, 2)
    assert reg.model.aliases["champion"] == "2"
    assert reg.model.aliases["challenger"] == "3"                 # the shadow model is never moved
    tags = reg.versions[2].tags
    assert tags["promotion_action"] == "rollback" and tags["replaced_version"] == "4"
    assert tags["promotion_reason"] == "FairnessGateBreached in production"
    assert pm.history(reg) == [4, 2]


def test_rollback_then_rollback_again_returns_to_the_history():
    reg = two_pipeline_runs()
    pm.rollback(reg, "first")
    assert pm.rollback(reg, "second")["to"] == 4
    assert pm.history(reg) == [4, 2, 4]


def test_promote_refuses_a_version_that_fails_the_fairness_gate():
    reg = two_pipeline_runs()
    with pytest.raises(pm.PromotionError, match="fails the fairness gate"):
        pm.promote(reg, 3, "try the plain LR")
    assert reg.model.aliases["champion"] == "4"                   # nothing changed


def test_promote_refuses_unknown_or_current_versions():
    reg = two_pipeline_runs()
    with pytest.raises(pm.PromotionError, match="no version 9"):
        pm.promote(reg, 9, "")
    with pytest.raises(pm.PromotionError, match="already @champion"):
        pm.promote(reg, 4, "")


def test_promote_refuses_a_passing_model_of_the_wrong_type():
    reg = FakeRegistry({1: (LR, 0.05), 2: (TO, 0.01)}, champion=2, challenger=1)
    with pytest.raises(pm.PromotionError, match="not a ThresholdOptimizer"):
        pm.promote(reg, 1, "")


def test_rollback_refuses_when_no_other_version_passes():
    reg = FakeRegistry({1: (LR, 0.212), 2: (TO, 0.010)}, champion=2, challenger=1)   # fresh Docker image
    with pytest.raises(pm.PromotionError, match="nothing to roll back to"):
        pm.rollback(reg, "")
    assert reg.model.aliases["champion"] == "2"
