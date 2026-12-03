from prometheus_client import CollectorRegistry, Gauge, generate_latest

registry = CollectorRegistry(auto_describe=True)
model_ready = Gauge(
    "credit_risk_model_ready",
    "Whether a validated model is loaded and ready for inference.",
    registry=registry,
)
model_ready.set(0)


def render_metrics() -> bytes:
    return generate_latest(registry)
