import logging
import os
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from credit_risk.api.observability import observe_http
from credit_risk.api.schemas import ScoreRequest, ScoreResponse
from credit_risk.application.scoring import (
    InferenceFailure,
    ModelUnavailableError,
    ScoringModel,
    score_applications,
)
from credit_risk.domain.features import CONTRACT_VERSION
from credit_risk.infrastructure.metrics import (
    inference_duration,
    inference_errors,
    render_metrics,
    set_model_ready,
)
from credit_risk.infrastructure.onnx_model import ModelArtifactError, OnnxRiskModel

logger = logging.getLogger(__name__)
ModelLoader = Callable[[], ScoringModel | None]


def load_configured_model() -> OnnxRiskModel | None:
    model_path = os.getenv("CREDIT_RISK_MODEL_PATH")
    manifest_path = os.getenv("CREDIT_RISK_MODEL_MANIFEST_PATH")
    if not model_path and not manifest_path:
        return None
    if not model_path or not manifest_path:
        raise ModelArtifactError("incomplete_model_configuration")
    return OnnxRiskModel.load(Path(model_path), Path(manifest_path))


def create_app(model_loader: ModelLoader = load_configured_model) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        try:
            model = model_loader()
        except ModelArtifactError as error:
            model = None
            logger.error("model_load_failed code=%s", error.code)
        application.state.scoring_model = model
        application.state.model_version = model.model_version if model is not None else None
        set_model_ready(application.state.model_version)
        yield
        application.state.scoring_model = None
        application.state.model_version = None
        set_model_ready(None)

    application = FastAPI(title="Credit Risk API", version="1.0.0", lifespan=lifespan)
    application.state.scoring_model = None
    application.state.model_version = None
    application.middleware("http")(observe_http)

    @application.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, _error: RequestValidationError) -> JSONResponse:
        _ = (_request, _error)
        return JSONResponse(status_code=422, content={"code": "INVALID_INPUT_SCHEMA"})

    @application.get("/health/live", include_in_schema=False)
    def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/health/ready", include_in_schema=False)
    def readiness(request: Request) -> Response:
        model = request.app.state.scoring_model
        if model is None:
            return JSONResponse(status_code=503, content={"code": "MODEL_UNAVAILABLE"})
        return JSONResponse(status_code=200, content={"status": "ready"})

    @application.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(
            content=render_metrics(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @application.post(
        "/v1/credit-risk/score",
        response_model=ScoreResponse,
        responses={
            422: {"description": "INVALID_INPUT_SCHEMA"},
            500: {"description": "INFERENCE_FAILED"},
            503: {"description": "MODEL_UNAVAILABLE"},
        },
    )
    def score(payload: ScoreRequest, request: Request) -> Response:
        model: ScoringModel | None = request.app.state.scoring_model
        if model is None:
            return JSONResponse(status_code=503, content={"code": "MODEL_UNAVAILABLE"})

        started = perf_counter()
        try:
            scores = score_applications(
                model,
                [application.features.model_dump() for application in payload.applications],
            )
        except ModelUnavailableError:
            return JSONResponse(status_code=503, content={"code": "MODEL_UNAVAILABLE"})
        except InferenceFailure:
            inference_errors.labels("inference_failed").inc()
            return JSONResponse(status_code=500, content={"code": "INFERENCE_FAILED"})
        finally:
            inference_duration.labels(model.model_version).observe(perf_counter() - started)

        return ScoreResponse(
            contract_version=CONTRACT_VERSION,
            request_id=payload.request_id or str(uuid4()),
            model_version=model.model_version,
            results=[
                {
                    "prediction_id": str(uuid4()),
                    "default_probability": item.default_probability,
                    "repayment_probability": item.repayment_probability,
                }
                for item in scores
            ],
        )

    return application


app = create_app()
