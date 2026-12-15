"""Production monitoring: Prometheus metrics published on /metrics (Course 8).

Layer 2 (service), the RED metrics:
  Rate and Errors -> http_requests_total{endpoint, method, status}   (Counter)
  Duration        -> http_request_duration_seconds{endpoint}         (Histogram, gives p95)

Layer 3 (model), label-free signals recorded for every defendant scored in production:
  decisions per group and version, the score distribution, the inputs (age, priors,
  charge), champion/challenger agreement (shadow), and which versions are loaded.

Labels use the route template (e.g. "/predict"), never a raw URL or an ID:
one label value = one time series, so high-cardinality values belong in logs.
"""
import time

import pandas as pd
from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from starlette.routing import Match

disable_created_metrics()       # drop the automatic *_created timestamp series (noise)

REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests handled by the API",
    ["endpoint", "method", "status"],
)
LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time to handle one HTTP request",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# ---------- Layer 3: model ----------
# Every label has a handful of values (2 groups, 2 versions, 2 decisions): low cardinality.
PREDICTIONS = Counter(
    "model_predictions_total",
    "Decisions served, per model version and group",
    ["model_version", "alias", "group", "decision"],
)
SCORE = Histogram(
    "model_score",
    "Logistic regression probability of two-year recidivism",
    ["group"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
INPUT_AGE = Histogram(
    "model_input_age", "Age of scored defendants", ["group"],
    buckets=(20, 25, 30, 35, 40, 45, 50, 60, 70, 100),
)
INPUT_PRIORS = Histogram(
    "model_input_priors_count", "Prior offences of scored defendants", ["group"],
    buckets=(0, 1, 2, 3, 5, 8, 12, 20, 40),
)
INPUT_CHARGE = Counter(
    "model_input_charge_total", "Charge degree of scored defendants (F or M)", ["group", "charge"],
)
SHADOW = Counter(
    "model_shadow_comparisons_total",
    "Champion vs challenger decision on the same defendant (Course 4: shadow)",
    ["agree"],
)
MODEL_INFO = Gauge("model_info", "Registered model versions loaded by the API", ["alias", "version"])


def set_model_info(versions: dict) -> None:
    """versions = {"champion": "4", "challenger": "3"}"""
    MODEL_INFO.clear()
    for alias, version in versions.items():
        MODEL_INFO.labels(alias, str(version)).set(1)


def record_predictions(scored: pd.DataFrame, versions: dict) -> None:
    """Record layer-3 metrics for defendants scored in production.

    `scored` has the inputs (age, priors_count, c_charge_degree, race) and the outputs
    (logreg_probability, challenger_high_risk, champion_high_risk).
    """
    for r in scored.itertuples(index=False):
        group = r.race
        for alias, high in (("champion", r.champion_high_risk), ("challenger", r.challenger_high_risk)):
            PREDICTIONS.labels(str(versions[alias]), alias, group, "high" if high else "low").inc()
        SCORE.labels(group).observe(float(r.logreg_probability))
        INPUT_AGE.labels(group).observe(r.age)
        INPUT_PRIORS.labels(group).observe(r.priors_count)
        INPUT_CHARGE.labels(group, r.c_charge_degree).inc()
        SHADOW.labels(str(bool(r.champion_high_risk) == bool(r.challenger_high_risk)).lower()).inc()


# ---------- Layer 2: service ----------
NOT_COUNTED = {"/metrics"}      # Prometheus' own scrapes would only add noise


def _endpoint(request: Request) -> str:
    """Route template such as "/predict"; "unmatched" for unknown URLs (404s)."""
    route = request.scope.get("route")              # set for our own API routes
    if route is not None:
        return route.path
    for candidate in request.app.router.routes:     # built-in pages: /docs, /openapi.json
        match, _ = candidate.matches(request.scope)
        if match == Match.FULL:
            return getattr(candidate, "path", "unmatched")
    return "unmatched"


def instrument(app: FastAPI) -> None:
    """Count and time every request, and publish the numbers on GET /metrics."""

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        start = time.perf_counter()
        status = 500                                   # if the handler crashes
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            endpoint = _endpoint(request)
            if endpoint not in NOT_COUNTED:
                REQUESTS.labels(endpoint, request.method, str(status)).inc()
                LATENCY.labels(endpoint).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
