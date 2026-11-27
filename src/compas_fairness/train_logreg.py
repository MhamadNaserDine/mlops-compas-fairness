"""Step d: own logistic regression on age, priors_count, c_charge_degree.

Race is NOT used as a feature. Trained on the train split,
audited on the test split with the same metrics as the vendor score.
"""
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from compas_fairness import config as cfg
from compas_fairness.metrics import audit

MODEL_NAME = "logreg"
FEATURES = cfg.NUM_FEATURES + cfg.CAT_FEATURES
DECISION_THRESHOLD = 0.5          # probability >= 0.5 -> high risk
MODEL_PATH = cfg.MODELS_DIR / "logreg.joblib"


def load_split(path):
    """Return X (features), y (target), A (race) for one split."""
    df = pd.read_csv(path)
    return df[FEATURES], df[cfg.TARGET], df[cfg.SENSITIVE]


def build_model() -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), cfg.NUM_FEATURES),
        ("cat", OneHotEncoder(drop="if_binary"), cfg.CAT_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def main():
    X_train, y_train, A_train = load_split(cfg.TRAIN_CSV)
    X_test, y_test, A_test = load_split(cfg.TEST_CSV)

    model = build_model()
    model.fit(X_train, y_train)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}\n")

    # Coefficients (on standardized features)
    names = model[:-1].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    print("Coefficients (positive = higher risk):")
    for n, c in zip(names, coefs):
        print(f"  {n:<28} {c:+.3f}")

    # Overall performance on the test split
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= DECISION_THRESHOLD).astype(int)
    print(f"\nTest AUC:      {roc_auc_score(y_test, proba):.3f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.3f}")

    # Fairness audit (same as the vendor score)
    table, summary = audit(y_test, y_pred, A_test, MODEL_NAME)
    table["n"] = table["n"].astype(int)

    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.TABLES_DIR / f"{MODEL_NAME}_by_group.csv", index=False)
    with open(cfg.TABLES_DIR / f"{MODEL_NAME}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nLogistic regression audit (proba >= {DECISION_THRESHOLD}), "
          f"TEST split, n = {len(y_test)}\n")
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
