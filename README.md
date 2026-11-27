# COMPAS Fairness: The Impossibility Result in Practice

MLOps final project (Project F1), USJ – ESIB, Fall 2026.

Audits two recidivism risk scores (the COMPAS `decile_score` and our own logistic
regression) for **equalized odds** vs **calibration**, then applies Fairlearn's
**ThresholdOptimizer** (equalized-odds constraint) and re-checks calibration.

## Data source
ProPublica, *Machine Bias* (2016) — `compas-scores-two-years.csv` from
https://github.com/propublica/compas-analysis.
No licence file is provided in the repository; the data is used here for
educational purposes with citation to ProPublica (Angwin, Larson, Mattu & Kirchner, 2016).

## Setup