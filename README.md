# COMPAS Fairness: The Impossibility Result in Practice

[![CI](https://github.com/MhamadNaserDine/mlops-compas-fairness/actions/workflows/ci.yml/badge.svg)](https://github.com/MhamadNaserDine/mlops-compas-fairness/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/packaged%20with-uv-DE5FE9)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![Fairlearn](https://img.shields.io/badge/fairness-Fairlearn-5C2D91)
![Docker](https://img.shields.io/badge/demo-Docker-2496ED?logo=docker&logoColor=white)

MLOps final project (**Project F1**), USJ – ESIB, Fall 2026.

**Team:** Mhamad Naser Dine, Marwa Zeineddine and Ali Srour.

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
uv run compas-pipeline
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

## Demo application
Run the pipeline first, then:
```
uv run compas-dashboard
```
The browser opens **http://127.0.0.1:8000** by itself once the models are loaded (API documentation at `/docs`).
During development, `uv run uvicorn app.main:app --reload` restarts the server on every code change.

| Section | What it does |
|---|---|
| Overview | both claims side by side, and the pipeline behind the numbers |
| Audit | per-group error rates and PPV with 95% CIs for each model, plus the base-rate identity calculator |
| Calibration | calibration curves per group, and calibration of the decision |
| Mitigation | before/after ThresholdOptimizer, and the decision rules it learned |
| Threshold lab | set a cut-off per group; every metric recomputes live on the test split, with all 3,721 policies plotted |
| Score a defendant | live predictions from @challenger and @champion; same person, both groups; exportable case log |
| Batch scoring | score a CSV of up to 5,000 defendants with both versions; download the results |
| Model registry | every version of `compas-risk` from MLflow, with aliases and fairness tags |
| Model card | the generated model card |
| API console | every endpoint with an editable request, live response, timing and a ready-to-copy `curl` command |

API endpoints: `GET /api/health`, `POST /predict`, `POST /what-if`, `POST /api/predict-batch`,
`GET /fairness`, `GET /api/registry`, `GET /api/sample`, `GET /model-card`.

## Run the demo with Docker
No Python or uv needed, only Docker. The image runs the whole pipeline at build time
(downloads ProPublica's data, steps b → h, builds its own MLflow registry), then serves the API.
```
docker build -t compas-fairness-demo .
docker run --rm -p 8000:8000 --name compas-demo compas-fairness-demo
```
Open http://127.0.0.1:8000/docs. Stop with `docker stop compas-demo`.

The first build takes several minutes (dependencies); later builds reuse the cache.

## Tests and continuous integration
```
uv run pytest          # 33 tests
uv run ruff check .    # code quality
```
| Test file | What it checks |
|---|---|
| `tests/test_data.py` | ProPublica filters (7,214 → 6,172 → 5,278 rows), reproducible stratified split without leakage |
| `tests/test_metrics.py` | per-group TPR, FPR, PPV and equalized-odds difference on a hand-checked example; bootstrap CIs |
| `tests/test_fairness_results.py` | the report's findings: Chouldechova's identity, ProPublica's FPR gap, Northpointe's calibration, the fairness gate, the cost of mitigation |
| `tests/test_dashboard_data.py` | data served to the dashboard |
| `tests/test_api.py` | the API with the models loaded from the MLflow registry |

On every push, [GitHub Actions](.github/workflows/ci.yml) installs the locked dependencies on a clean Linux machine,
runs ruff, **reruns the whole pipeline, blocks the build if the champion fails the fairness gate
(equalized-odds difference ≤ 0.10)**, runs all tests, uploads the results, and builds the Docker image.

## Project structure
```
src/compas_fairness/   config, data, metrics, vendor_audit, train_logreg, calibration,
                       mitigate, pyfunc_model, tracking, model_card, pipeline, dashboard_data, serve
tests/                 pytest suite (data, metrics, fairness findings, API)
.github/workflows/      CI: lint, pipeline, fairness gate, tests, Docker build
app/main.py            FastAPI app (loads @champion / @challenger from MLflow)
app/static/            dashboard.html, the interactive console
reports/               report.md, figures/, tables/
model_card/            MODEL_CARD_TEMPLATE.md (text), MODEL_CARD.md (generated)
Dockerfile             builds data, models, MLflow registry and serves the demo
.dockerignore          files Docker must not copy into the image
```

## Disclaimer
Educational project. These models must not be used for real pre-trial, sentencing
or any other decision about people.