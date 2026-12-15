"""Production monitoring: Prometheus metrics published on /metrics (Course 8).

Layer 2 (service), the RED metrics:
  Rate and Errors -> http_requests_total{endpoint, method, status}   (Counter)
  Duration        -> http_request_duration_seconds{endpoint}         (Histogram, gives p95)

Labels use the route template (e.g. "/predict"), never a raw URL or an ID:
one label value = one time series, so high-cardinality values belong in logs.
"""
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, disable_created_metrics, generate_latest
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
