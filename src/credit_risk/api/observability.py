"""Aggregate HTTP telemetry without sending request data to the log sink."""

import json
import os
import sys
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from time import perf_counter

from fastapi import Request
from fastapi.responses import JSONResponse

from credit_risk.infrastructure.metrics import http_duration, http_requests

METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
ROUTES = frozenset(
    {
        "/health/live",
        "/health/ready",
        "/metrics",
        "/v1/credit-risk/score",
        "/docs",
        "/docs/oauth2-redirect",
        "/openapi.json",
        "/redoc",
    }
)
STATUSES = {status.value for status in HTTPStatus}


def emit_http(method: str, route: str, status: str, duration: float, model_version: str) -> None:
    line = json.dumps(
        {
            "event": "http_request",
            "timestamp": datetime.now(UTC).isoformat(timespec="microseconds"),
            "method": method,
            "route": route,
            "status": status,
            "duration_seconds": round(duration, 6),
            "model_version": model_version,
        },
        separators=(",", ":"),
    )
    destination = os.getenv("CREDIT_RISK_API_LOG_FILE", "logs/api/http.jsonl")
    if destination == "-":
        print(line, flush=True)
        return
    path = Path(destination)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as log:
            log.write((line + "\n").encode())
    except OSError:
        print('{"event":"http_log_write_failed"}', file=sys.stderr)


async def observe_http(request: Request, call_next):
    start = perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - Do not expose request-derived exception messages.
        response = JSONResponse(status_code=500, content={"code": "INTERNAL_ERROR"})
    path = request.scope.get("path")
    route = path if path in ROUTES else "unmatched"
    method = request.method if request.method in METHODS else "OTHER"
    status = str(response.status_code) if response.status_code in STATUSES else "other"
    elapsed = perf_counter() - start
    model_version = getattr(request.app.state, "model_version", None) or "unavailable"
    http_requests.labels(method, route, status).inc()
    http_duration.labels(method, route).observe(elapsed)
    emit_http(method, route, status, elapsed, model_version)
    return response
