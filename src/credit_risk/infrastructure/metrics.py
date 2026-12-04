from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

registry = CollectorRegistry(auto_describe=True)
model_ready = Gauge(
    "credit_risk_model_ready",
    "Whether a validated model is loaded and ready for inference.",
    labelnames=("model_version",),
    registry=registry,
)
model_ready.labels("unavailable").set(0)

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


def render_metrics() -> bytes:
    return generate_latest(registry)
