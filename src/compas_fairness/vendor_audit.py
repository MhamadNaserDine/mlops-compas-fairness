"""Step c: audit the vendor COMPAS score on the test split.

Rule from the project PDF: decile_score >= 5  ->  high risk (1).
Data source: ProPublica compas-analysis (2016).
"""
import json

import pandas as pd

from compas_fairness import config as cfg
from compas_fairness.metrics import audit

MODEL_NAME = "vendor_decile_ge5"


def vendor_predict(df: pd.DataFrame) -> pd.Series:
    """High risk = decile_score >= 5."""
    return (df[cfg.VENDOR_SCORE] >= cfg.VENDOR_THRESHOLD).astype(int)


def main():
    test = pd.read_csv(cfg.TEST_CSV)
    y_true = test[cfg.TARGET]
    A = test[cfg.SENSITIVE]
    y_pred = vendor_predict(test)

    table, summary = audit(y_true, y_pred, A, MODEL_NAME)
    table["n"] = table["n"].astype(int)

    # Save for the report and for MLflow (step g)
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.TABLES_DIR / f"{MODEL_NAME}_by_group.csv", index=False)
    with open(cfg.TABLES_DIR / f"{MODEL_NAME}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Vendor score audit (decile_score >= {cfg.VENDOR_THRESHOLD}), "
          f"TEST split, n = {len(test)}\n")
    cols = ["group", "n", "base_rate", "selection_rate", "TPR", "FPR", "FNR", "PPV"]
    print(table[cols].round(3).to_string(index=False))

    print("\n95% bootstrap confidence intervals:")
    for _, r in table.iterrows():
        print(f"  {r['group']:<17} (n={r['n']}): "
              f"FPR [{r['FPR_ci_low']:.3f}, {r['FPR_ci_high']:.3f}]   "
              f"FNR [{r['FNR_ci_low']:.3f}, {r['FNR_ci_high']:.3f}]   "
              f"PPV [{r['PPV_ci_low']:.3f}, {r['PPV_ci_high']:.3f}]")

    print("\nBetween-group differences:")
    for k, v in summary.items():
        if k != "model":
            print(f"  {k:<27} {v:.3f}")


if __name__ == "__main__":
    main()
