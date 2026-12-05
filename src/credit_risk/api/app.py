from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from credit_risk.api.observability import observe_http
from credit_risk.infrastructure.metrics import render_metrics

app = FastAPI(title="Credit Risk API", version="1.0.0")
app.middleware("http")(observe_http)


@app.get("/health/live", include_in_schema=False)
def liveness() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready", include_in_schema=False)
def readiness() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"code": "MODEL_UNAVAILABLE"},
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(
        content=render_metrics(),
        media_type=CONTENT_TYPE_LATEST,
    )
