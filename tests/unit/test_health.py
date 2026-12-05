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
    assert 'credit_risk_model_ready{model_version="unavailable"} 0.0' in response.text


def test_http_logs_and_metrics_exclude_request_content(tmp_path) -> None:
    response = client.post(
        "/unregistered-path-value?secret=query-value",
        headers={"Authorization": "Bearer token-value"},
        json={"income": "request-body-value"},
    )
    assert response.status_code == 404
    metrics = client.get("/metrics").text
    log = (tmp_path / "http.jsonl").read_text(encoding="utf-8")
    assert 'method="POST",route="unmatched",status="404"' in metrics
    assert '"route":"unmatched"' in log
    for secret in ("unregistered-path-value", "query-value", "token-value", "request-body-value"):
        assert secret not in metrics + log
