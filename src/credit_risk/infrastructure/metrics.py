from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

registry = CollectorRegistry(auto_describe=True)
model_ready = Gauge(
    "credit_risk_model_ready",
    "Whether a validated model is loaded and ready for inference.",
    labelnames=("model_version",),
    registry=registry,
)
model_ready.labels("unavailable").set(0)

inference_duration = Histogram(
    "credit_risk_inference_duration_seconds",
    "Duration of online model inference in seconds.",
    labelnames=("model_version",),
    registry=registry,
)
inference_errors = Counter(
    "credit_risk_inference_errors_total",
    "Online inference failures by bounded error type.",
    labelnames=("error_type",),
    registry=registry,
)

http_requests = Counter(
    "credit_risk_http_requests_total",
    "Completed HTTP requests.",
    ("method", "route", "status"),
    registry=registry,
)
http_duration = Histogram(
    "credit_risk_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("method", "route"),
    registry=registry,
)


def set_model_ready(model_version: str | None) -> None:
    model_ready.clear()
    label = model_version if model_version is not None else "unavailable"
    model_ready.labels(label).set(1 if model_version is not None else 0)


def render_metrics() -> bytes:
    return generate_latest(registry)
