# COMPAS Fairness: The Impossibility Result in Practice

MLOps final project (**Project F1**), USJ – ESIB, Fall 2026, by Mhamad Naser Dine.

A risk score helps judges decide on pre-trial release. In 2016 ProPublica showed that
COMPAS wrongly flagged Black defendants as high risk about twice as often as white
defendants; the vendor answered that the score was calibrated for both groups.
**Both were right.** This project reproduces both claims, shows why they cannot hold
together (different base rates), applies Fairlearn's **ThresholdOptimizer**
(equalized odds), and measures what it costs.

## Main results (test split, n = 1,584)

| | FPR African-American / Caucasian | PPV African-American / Caucasian | Equalized-odds diff. |
|---|---|---|---|
| Vendor `decile_score` ≥ 5 | 0.421 / 0.219 | 0.642 / 0.616 | 0.202 |
| Own logistic regression (p ≥ 0.5) | 0.355 / 0.156 | 0.680 / 0.661 | 0.212 |
| Own LR + ThresholdOptimizer | 0.348 / 0.354 | 0.662 / 0.534 | **0.010** |

Equal error rates are reached, but calibration of the label is lost (PPV gap 0.019 → 0.128).

## Deliverables
- **Report:** [`reports/report.md`](reports/report.md), which answers the 3 questions with figures
- **Model card:** [`model_card/MODEL_CARD.md`](model_card/MODEL_CARD.md), including the fairness section
- **Figures:** [`reports/figures/`](reports/figures/) · **Tables:** [`reports/tables/`](reports/tables/)
- **Demo:** FastAPI app in [`app/main.py`](app/main.py), also runnable with Docker

## Data source
ProPublica, *Machine Bias* (2016): `compas-scores-two-years.csv` from
https://github.com/propublica/compas-analysis (7,214 defendants, Broward County, Florida).
No licence file is provided in that repository; the data is used here for education,
citing ProPublica (Angwin, Larson, Mattu & Kirchner, 2016). The CSV is downloaded by
the code and is not committed.

## Setup
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Runs on a laptop CPU.
```
git clone https://github.com/MhamadNaserDine/mlops-compas-fairness.git
cd mlops-compas-fairness
uv sync
```

## Run everything (steps b → h)
```
uv run python -m compas_fairness.pipeline
```
Takes under a minute. With the fixed seed (42) and `uv.lock`, every run gives the same numbers.

Or step by step:

| Step | Command | Output |
|---|---|---|
| b. Data + ProPublica filters + stratified 70/30 split (seed 42) | `uv run python -m compas_fairness.data` | `data/processed/`, `reports/tables/data_summary.csv` |
| c. Vendor score audit | `uv run python -m compas_fairness.vendor_audit` | per-group table |
| d. Own logistic regression | `uv run python -m compas_fairness.train_logreg` | `models/logreg.joblib`, per-group table |
| e. Calibration curves | `uv run python -m compas_fairness.calibration` | `calibration_*.png` |
| f. ThresholdOptimizer + re-check | `uv run python -m compas_fairness.mitigate` | `mitigation_*.png`, `label_calibration.png` |
| g. MLflow tracking + registry | `uv run python -m compas_fairness.tracking` | `compas-risk` @champion / @challenger |
| h. Model card | `uv run python -m compas_fairness.model_card` | `model_card/MODEL_CARD.md` |

## MLflow UI
```
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open http://127.0.0.1:5000. Registered model **`compas-risk`**:
- **@challenger:** logistic regression (fairness gate fail)
- **@champion:** LR + ThresholdOptimizer (passes the gate: equalized-odds difference ≤ 0.10)

Each run logs per-group selection rate, TPR, FPR, FNR, PPV and group sizes
(with 95% bootstrap CIs); fairness numbers are tags on each model version,
and the model card is logged with the @champion version.

## Demo API
Run the pipeline first, then:
```
uv run uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs.

| Endpoint | What it shows |
|---|---|
| `GET /` | loaded model versions |
| `POST /predict` | decision of @challenger vs @champion for one defendant |
| `POST /what-if` | same person, both groups: does the decision depend on race? Try `{"age": 32, "priors_count": 2, "c_charge_degree": "F"}` |
| `GET /fairness` | per-group audit results of the three models |
| `GET /model-card` | the model card |

## Run the demo with Docker
No Python or uv needed, only Docker. The image runs the whole pipeline at build time
(downloads ProPublica's data, steps b → h, builds its own MLflow registry), then serves the API.
```
docker build -t compas-fairness-demo .
docker run --rm -p 8000:8000 --name compas-demo compas-fairness-demo
```
Open http://127.0.0.1:8000/docs. Stop with `docker stop compas-demo`.

The first build takes several minutes (dependencies); later builds reuse the cache.

## Project structure
```
src/compas_fairness/   config, data, metrics, vendor_audit, train_logreg, calibration,
                       mitigate, pyfunc_model, tracking, model_card, pipeline
app/main.py            FastAPI demo (loads @champion / @challenger from MLflow)
reports/               report.md, figures/, tables/
model_card/            MODEL_CARD_TEMPLATE.md (text), MODEL_CARD.md (generated)
Dockerfile             builds data, models, MLflow registry and serves the demo
.dockerignore          files Docker must not copy into the image
```

## Disclaimer
Educational project. These models must not be used for real pre-trial, sentencing
or any other decision about people.