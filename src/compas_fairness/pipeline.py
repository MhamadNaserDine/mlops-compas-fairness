"""Run the whole project in order (steps b -> h).

    uv run python -m compas_fairness.pipeline

Each run creates new MLflow runs and new registered model versions;
the @champion / @challenger aliases move to the newest versions.
"""
import time

from compas_fairness import (calibration, data, mitigate, model_card, tracking,
                             train_logreg, vendor_audit)

STEPS = [
    ("b. Data: download, ProPublica filters, stratified split", data.main),
    ("c. Vendor score audit (decile_score >= 5)", vendor_audit.main),
    ("d. Own logistic regression + audit", train_logreg.main),
    ("e. Calibration curves per group", calibration.main),
    ("f. ThresholdOptimizer (equalized odds) + re-check", mitigate.main),
    ("g. MLflow tracking + registry + aliases", tracking.main),
    ("h. Model card -> MLflow", model_card.main),
]


def main():
    start = time.time()
    for title, fn in STEPS:
        print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        t0 = time.time()
        fn()
        print(f"-- done in {time.time() - t0:.1f}s")
    print(f"\nPipeline finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()