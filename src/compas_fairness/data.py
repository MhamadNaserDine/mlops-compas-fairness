"""Step b: download ProPublica COMPAS data, apply ProPublica's filters,
keep two groups, make a stratified 70/30 split with a fixed seed.

Data source: ProPublica, compas-analysis repository (2016),
compas-scores-two-years.csv. No licence file in the repo; cited as source.
"""
import hashlib
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from compas_fairness import config as cfg

# Columns we keep (same as ProPublica's analysis, plus id for traceability)
KEEP_COLS = [
    "id", "age", "c_charge_degree", "race", "sex", "priors_count",
    "days_b_screening_arrest", "decile_score", "score_text",
    "is_recid", "two_year_recid",
]

# ProPublica's filters, in their order (Compas Analysis.ipynb).
# NaN comparisons are False in pandas, so rows with missing
# days_b_screening_arrest are dropped, exactly like dplyr::filter in R.
PROPUBLICA_FILTERS = [
    ("days_b_screening_arrest <= 30",  lambda d: d["days_b_screening_arrest"] <= 30),
    ("days_b_screening_arrest >= -30", lambda d: d["days_b_screening_arrest"] >= -30),
    ("is_recid != -1",                 lambda d: d["is_recid"] != -1),
    ('c_charge_degree != "O"',         lambda d: d["c_charge_degree"] != "O"),
    # pandas reads the text "N/A" as NaN, so we drop both NaN and "N/A"
    ('score_text != "N/A"',            lambda d: d["score_text"].notna() & (d["score_text"] != "N/A")),
]


def download_raw(force: bool = False):
    """Download the raw CSV once and print its SHA-256 (data provenance)."""
    cfg.DATA_RAW.mkdir(parents=True, exist_ok=True)
    if force or not cfg.RAW_CSV.exists():
        print(f"Downloading {cfg.RAW_CSV_URL}")
        urllib.request.urlretrieve(cfg.RAW_CSV_URL, cfg.RAW_CSV)
    else:
        print(f"Raw file already present: {cfg.RAW_CSV}")
    sha = hashlib.sha256(cfg.RAW_CSV.read_bytes()).hexdigest()
    print(f"SHA-256: {sha}")
    return cfg.RAW_CSV


def apply_propublica_filters(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply ProPublica's standard filters, printing the row count after each."""
    df = raw[KEEP_COLS].copy()
    print(f"\nRaw rows: {len(df)}")
    for label, mask_fn in PROPUBLICA_FILTERS:
        df = df[mask_fn(df)]
        print(f"  after {label:<32} -> {len(df)} rows")
    return df.reset_index(drop=True)


def keep_two_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the two groups compared in the project."""
    df = df[df[cfg.SENSITIVE].isin(cfg.GROUPS)].reset_index(drop=True)
    print(f"  after keeping {cfg.GROUPS} -> {len(df)} rows")
    return df


def stratified_split(df: pd.DataFrame):
    """70/30 split, stratified on race x outcome, fixed seed."""
    strata = df[cfg.SENSITIVE] + "|" + df[cfg.TARGET].astype(str)
    train, test = train_test_split(
        df, test_size=cfg.TEST_SIZE, stratify=strata, random_state=cfg.SEED
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def group_summary(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Group size, number of recidivists and base rate p = P(Y=1 | A)."""
    g = df.groupby(cfg.SENSITIVE)[cfg.TARGET].agg(
        n="size", recidivists="sum", base_rate="mean"
    )
    total = pd.DataFrame(
        {"n": [len(df)], "recidivists": [int(df[cfg.TARGET].sum())],
         "base_rate": [df[cfg.TARGET].mean()]},
        index=["All"],
    )
    out = pd.concat([g, total])
    out.index.name = "group"
    out.insert(0, "split", split_name)
    return out.reset_index()


def main():
    download_raw()
    raw = pd.read_csv(cfg.RAW_CSV)

    df = apply_propublica_filters(raw)
    df = keep_two_groups(df)
    train, test = stratified_split(df)

    cfg.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_csv(cfg.TRAIN_CSV, index=False)
    test.to_csv(cfg.TEST_CSV, index=False)
    print(f"\nSaved {cfg.TRAIN_CSV.name} ({len(train)} rows) "
          f"and {cfg.TEST_CSV.name} ({len(test)} rows)")

    summary = pd.concat([
        group_summary(df, "full"),
        group_summary(train, "train"),
        group_summary(test, "test"),
    ], ignore_index=True)

    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.TABLES_DIR / "data_summary.csv", index=False)

    print("\nGroup sizes and base rates p = P(two_year_recid = 1 | race):")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
