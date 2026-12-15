# COMPAS Fairness: The Impossibility Result in Practice

[![CI](https://github.com/MhamadNaserDine/mlops-compas-fairness/actions/workflows/ci.yml/badge.svg)](https://github.com/MhamadNaserDine/mlops-compas-fairness/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/packaged%20with-uv-DE5FE9)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![Fairlearn](https://img.shields.io/badge/fairness-Fairlearn-5C2D91)
![Docker](https://img.shields.io/badge/demo-Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/dashboards-Grafana-F46800?logo=grafana&logoColor=white)

MLOps final project (**Project F1**), USJ – ESIB, Fall 2026.

**Team:** Mhamad Naser Dine, Marwa Zeineddine and Ali Srour.

A risk score helps judges decide on pre-trial release. In 2016 ProPublica showed that
COMPAS wrongly flagged Black defendants as high risk about twice as often as white
defendants; the vendor answered that the score was calibrated for both groups.
**Both were right.** This project reproduces both claims, shows why they cannot hold
together (different base rates), applies Fairlearn's **ThresholdOptimizer**
(equalized odds), and measures what it costs.

It then follows the fair model **into production**: Prometheus metrics, drift detection,
live per-group fairness from delayed outcomes, Grafana dashboards, alert rules with runbooks,
and a rollback that refuses any version failing the fairness gate.

## Main results (test split, n = 1,584)

| | FPR African-American / Caucasian | PPV African-American / Caucasian | Equalized-odds diff. |
|---|---|---|---|
| Vendor `decile_score` ≥ 5 | 0.421 / 0.219 | 0.642 / 0.616 | 0.202 |
| Own logistic regression (p ≥ 0.5) | 0.355 / 0.156 | 0.680 / 0.661 | 0.212 |
| Own LR + ThresholdOptimizer | 0.348 / 0.354 | 0.662 / 0.534 | **0.010** |

Equal error rates are reached, but calibration of the label is lost (PPV gap 0.019 → 0.128).

**In production (simulated traffic):** when the population or the outcome rule changes, the champion's
live equalized-odds difference rises above 0.10 again, and in the concept-drift case **without any input drift**.
Fairness measured once on a test split does not stay true by itself: it has to be monitored.

## Deliverables
- **Report:** [`reports/report.md`](reports/report.md), which answers the 3 questions with figures
- **Model card:** [`model_card/MODEL_CARD.md`](model_card/MODEL_CARD.md), including the fairness section
- **Figures:** [`reports/figures/`](reports/figures/) · **Tables:** [`reports/tables/`](reports/tables/)
- **Demo:** FastAPI app in [`app/main.py`](app/main.py), also runnable with Docker
- **Monitoring:** Prometheus + Grafana stack in [`monitoring/`](monitoring/), runbooks in [`docs/runbooks.md`](docs/runbooks.md)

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
Takes under a minute. With the fixed seed (42) and `uv.lock`, every run gives the same numbers
(the Docker build re-runs it from scratch and gets the same results).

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

## Commands

| Command | What it does |
|---|---|
| `uv run compas-pipeline` | data → audits → models → MLflow registry → model card |
| `uv run compas-dashboard` | the demo app and API on http://127.0.0.1:8000 |
| `uv run compas-simulate` | sends simulated traffic with drift and delayed outcomes to the API |
| `uv run compas-model status` | registry versions, aliases, EOD, fairness gate, promotion history |
| `uv run compas-model rollback` / `promote N` | moves `@champion`, refused if the version fails the fairness gate |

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

**API endpoints**

| Group | Endpoints |
|---|---|
| Scoring | `POST /predict`, `POST /api/predict-batch`, `POST /what-if` (not recorded) |
| Delayed outcomes | `POST /feedback`, `POST /api/feedback-batch` (true outcome joined by `request_id`) |
| Monitoring | `GET /metrics` (Prometheus), `GET /api/drift`, `GET /api/performance` |
| Registry | `GET /api/registry`, `POST /api/admin/reload` (load the new `@champion` without restart) |
| Other | `GET /api/health`, `GET /fairness`, `GET /api/sample`, `GET /model-card` |

## Production monitoring (Prometheus + Grafana)

One command starts the API, Prometheus and Grafana (Docker only):
```
docker compose up -d --build
docker compose --profile simulate run --rm simulator --interval 1
```

| Service | Address | What you see |
|---|---|---|
| API + dashboard | http://localhost:8000 | the demo; raw metrics at `/metrics` |
| Prometheus | http://localhost:9090 | metrics, PromQL, `/alerts` (inactive → pending → firing) |
| Grafana | http://localhost:3000 | the **COMPAS risk model: live monitoring** dashboard, opened directly (demo: no login) |

Stop with `docker compose down` (add `-v` to also delete the prediction log and Prometheus data).

### What is monitored: the four layers (Course 8)

| Layer | Metrics | Needs labels? |
|---|---|---|
| Service (RED) | requests/s, 5xx error rate, p95 latency per endpoint | no |
| Model outputs | decisions per version and group, score distribution, inputs (age, priors, charge), champion/challenger agreement (shadow, Course 4), loaded versions | no |
| Drift | PSI and Kolmogorov-Smirnov D per signal, sliding window of 500 defendants vs the test split (PSI < 0.10 stable, 0.10–0.25 watch, > 0.25 act) | no |
| Performance & fairness | live accuracy, TPR / FPR / PPV / base rate **per group** with 95% CIs, live equalized-odds difference, on the last 1,000 labelled predictions (at least 30 per group) | yes, delayed |

Every prediction gets a `request_id` and is written to a prediction log; the true outcome arrives later
through `/feedback` and is joined to it (label delay). All metric labels have a handful of values
(2 groups, 2 aliases): no cardinality explosion.

### Simulated traffic: three kinds of drift

COMPAS has no live traffic, so `compas-simulate` replays defendants from the test split through the API,
in phases, and sends their true outcomes 10 batches later.

| Phase | What changes | Drift metrics (PSI) | Live fairness (champion EOD) |
|---|---|---|---|
| normal | nothing | all < 0.05 | 0.01–0.09, within the gate (noisy on small windows) |
| covariate, P(X) | 6× more defendants under 30 | **age 0.7–0.9, score 0.3: act** | rises to 0.10–0.19 |
| prior, P(Y) | re-offenders 3× more frequent | small | back within the gate |
| concept, P(Y\|X) | same inputs, re-offence halves for African-American defendants | **all < 0.05: no drift visible** | **0.11–0.15: gate breached** |

The concept phase is the key case: **drift is not degradation**, and degradation can happen without drift.
Only the delayed outcomes reveal it.

![Drift row](reports/figures/grafana_drift.png)
![Fairness row](reports/figures/grafana_fairness.png)

### Alerts and runbooks

[`monitoring/prometheus/alerts.yml`](monitoring/prometheus/alerts.yml): 11 rules. Each one must hold for its whole
`for:` time and on enough data (≥ 100 defendants for drift, ≥ 300 labels and ≥ 30 per group for fairness),
so a single noisy reading never fires an alert.

| Alert | Severity | Fires when |
|---|---|---|
| FairnessGateBreached | critical | champion live EOD > 0.10 |
| FprGapBetweenGroups | warning | live FPR differs by > 10 points between groups |
| AccuracyDrop | warning | champion live accuracy < 60% |
| LabelsStopped | warning | predictions but no outcomes for 10 min |
| InputDriftAct / InputDriftWatch | warning / info | input PSI > 0.25 / 0.10–0.25 |
| OutputDrift | warning | score or decision PSI > 0.25 |
| ShadowDisagreement | info | champion and challenger agree on < 70% of defendants |
| ApiDown / HighErrorRate / HighLatencyP95 | critical / critical / warning | service down / > 5% errors / p95 > 1 s |

Every alert links to its section in [`docs/runbooks.md`](docs/runbooks.md): what it means, what to check,
and which decision to take: **fix, accept, retrain or roll back**.
`for:` times are short (1–2 min) for the demo; production would use 15 min or more.

### Closing the loop: rollback guarded by the fairness gate

```
uv run compas-model status
uv run compas-model rollback --reason "FairnessGateBreached" --reload http://127.0.0.1:8000
uv run compas-model promote 4 --reason "retrained, gate passed" --reload http://127.0.0.1:8000
```
A rollback is not a rebuild: all versions stay in the MLflow registry, only `@champion` moves, and
`--reload` makes the running API load it (`POST /api/admin/reload`) with no restart.
The command **refuses** any version that fails the fairness gate (EOD > 0.10), never moves `@challenger`,
and records who, when and why on the model version and in a `champion_history` tag.
In Docker: `docker compose exec api compas-model status`.

## Run only the demo with Docker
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
uv run pytest          # 75 tests
uv run ruff check .    # code quality
```
| Test file | What it checks |
|---|---|
| `tests/test_data.py` | ProPublica filters (7,214 → 6,172 → 5,278 rows), reproducible stratified split without leakage |
| `tests/test_metrics.py` | per-group TPR, FPR, PPV and equalized-odds difference on a hand-checked example; bootstrap CIs |
| `tests/test_fairness_results.py` | the report's findings: Chouldechova's identity, ProPublica's FPR gap, Northpointe's calibration, the fairness gate, the cost of mitigation |
| `tests/test_dashboard_data.py` | data served to the dashboard |
| `tests/test_api.py` | the API with the models from the MLflow registry: scoring, delayed labels, live fairness, drift, reload |
| `tests/test_monitoring.py` | Prometheus metrics: route names, status codes, no raw URLs, model metrics |
| `tests/test_drift.py` | PSI (course example 0.241), KS D, sliding window, stable vs shifted traffic |
| `tests/test_prediction_log.py` | prediction log, label join, per-group rates and CIs |
| `tests/test_simulate.py` | each simulator phase creates the intended drift; outcomes arrive late |
| `tests/test_observability.py` | every Grafana query and alert uses a real metric; every alert has a severity, a `for:` and a runbook |
| `tests/test_promote.py` | rollback/promotion: gate refusal, history, audit tags, challenger never moved |
| `monitoring/prometheus/alerts_test.yml` | promtool unit tests: alerts fire when they should, and not on too little data |

On every push, [GitHub Actions](.github/workflows/ci.yml) runs three jobs on clean Linux machines:
1. **pipeline:** installs the locked dependencies, runs ruff, **reruns the whole pipeline, blocks the build if the
   champion fails the fairness gate (equalized-odds difference ≤ 0.10)**, runs all tests, uploads the results;
2. **docker:** builds the Docker image;
3. **monitoring:** `promtool check config` and `promtool test rules` on the Prometheus config and alert rules.

## Project structure
```
src/compas_fairness/   config, data, metrics, vendor_audit, train_logreg, calibration,
                       mitigate, pyfunc_model, tracking, model_card, pipeline, dashboard_data, serve
                       monitoring (Prometheus metrics), drift (PSI, KS), prediction_log (delayed labels),
                       simulate (traffic generator), promote (rollback / promotion)
tests/                 pytest suite (data, metrics, fairness findings, API, monitoring)
.github/workflows/     CI: pipeline + fairness gate + tests, Docker build, promtool
app/main.py            FastAPI app (loads @champion / @challenger from MLflow, exposes /metrics)
app/static/            dashboard.html, the interactive console
monitoring/prometheus/ prometheus.yml, alerts.yml, alerts_test.yml
monitoring/grafana/    provisioned data source and dashboard
docs/runbooks.md       what to do when each alert fires
reports/               report.md, figures/, tables/
model_card/            MODEL_CARD_TEMPLATE.md (text), MODEL_CARD.md (generated)
Dockerfile             builds data, models, MLflow registry and serves the demo
docker-compose.yml     API + Prometheus + Grafana (+ optional simulator)
```

## Disclaimer
Educational project. These models must not be used for real pre-trial, sentencing
or any other decision about people.
