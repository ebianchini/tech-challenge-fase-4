from fastapi.testclient import TestClient

from credit_risk.api.app import app

client = TestClient(app)


def test_liveness_reports_running_process() -> None:
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_fails_when_no_model_is_loaded() -> None:
    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"code": "MODEL_UNAVAILABLE"}


def test_metrics_endpoint_reports_model_not_ready() -> None:
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "credit_risk_model_ready 0.0" in response.text
