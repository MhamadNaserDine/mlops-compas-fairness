"""Step b: ProPublica filters, two groups, stratified 70/30 split."""
import numpy as np
import pandas as pd
from conftest import needs_raw, needs_split

from compas_fairness import config as cfg
from compas_fairness import data

AA, C = cfg.GROUPS


def _toy_raw() -> pd.DataFrame:
    """Six defendants; only the first one passes every ProPublica filter."""
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "age": [30] * 6,
        "c_charge_degree": ["F", "F", "O", "M", "F", "F"],      # 3: traffic offence
        "race": [AA] * 3 + [C] * 3,
        "sex": ["Male"] * 6,
        "priors_count": [0] * 6,
        "days_b_screening_arrest": [0, 45, 0, -10, np.nan, 0],  # 2: too late, 5: missing
        "decile_score": [5] * 6,
        "score_text": ["High", "Low", "Low", np.nan, "Low", "N/A"],  # 4: "N/A" read as NaN
        "is_recid": [1, 0, 1, 0, 0, -1],                        # 6: no case record
        "two_year_recid": [1, 0, 1, 0, 0, 0],
    })


def test_filters_drop_every_invalid_row():
    out = data.apply_propublica_filters(_toy_raw())
    assert out["id"].tolist() == [1]


def test_keep_two_groups_drops_other_races():
    df = pd.DataFrame({"race": [AA, C, "Hispanic", "Other"], cfg.TARGET: [1, 0, 1, 0]})
    assert set(data.keep_two_groups(df)["race"]) == {AA, C}


@needs_raw
def test_row_counts_match_propublica():
    raw = pd.read_csv(cfg.RAW_CSV)
    assert len(raw) == 7214
    filtered = data.apply_propublica_filters(raw)
    assert len(filtered) == 6172                      # ProPublica's published count
    two = data.keep_two_groups(filtered)
    assert len(two) == 5278
    assert (two["race"] == AA).sum() == 3175
    assert (two["race"] == C).sum() == 2103


@needs_raw
def test_split_is_reproducible_stratified_and_disjoint():
    df = data.keep_two_groups(data.apply_propublica_filters(pd.read_csv(cfg.RAW_CSV)))
    train, test = data.stratified_split(df)
    train2, test2 = data.stratified_split(df)
    assert test["id"].tolist() == test2["id"].tolist()          # fixed seed
    assert (len(train), len(test)) == (3694, 1584)              # 70/30
    assert not set(train["id"]) & set(test["id"])               # no leakage
    for g in cfg.GROUPS:                                        # stratified by race x outcome
        rate_train = train.loc[train["race"] == g, cfg.TARGET].mean()
        rate_test = test.loc[test["race"] == g, cfg.TARGET].mean()
        assert abs(rate_train - rate_test) < 0.01


@needs_raw
@needs_split
def test_saved_test_split_matches_the_code():
    df = data.keep_two_groups(data.apply_propublica_filters(pd.read_csv(cfg.RAW_CSV)))
    _, test = data.stratified_split(df)
    saved = pd.read_csv(cfg.TEST_CSV)
    assert sorted(saved["id"]) == sorted(test["id"])
