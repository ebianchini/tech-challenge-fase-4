from fastapi.testclient import TestClient

from credit_risk.api.app import create_app
from credit_risk.application.scoring import InferenceFailure


def request_body() -> dict:
    return {
        "contract_version": "1.0",
        "request_id": "request-123",
        "applications": [
            {
                "features": {
                    "annual_income": 62000.0,
                    "monthly_income": 5166.67,
                    "debt_to_income_ratio": 0.21,
                    "credit_score": 710,
                    "loan_amount": 12000.0,
                    "loan_term": 36,
                    "num_of_open_accounts": 4,
                    "total_credit_limit": 48000.0,
                    "delinquency_history": 0,
                    "public_records": 0,
                    "num_of_delinquencies": 0,
                    "employment_status": "New category",
                    "loan_purpose": "Car",
                }
            }
        ],
    }


class FixedModel:
    model_version = "a" * 64

    def predict_default(self, applications):
        return [0.2] * len(applications)


def test_score_endpoint_returns_probabilities_for_unknown_categories() -> None:
    with TestClient(create_app(lambda: FixedModel())) as client:
        response = client.post("/v1/credit-risk/score", json=request_body())

    assert response.status_code == 200
    result = response.json()
    assert result["contract_version"] == "1.0"
    assert result["request_id"] == "request-123"
    assert result["model_version"] == "a" * 64
    assert len(result["results"]) == 1
    assert result["results"][0]["default_probability"] == 0.2
    assert result["results"][0]["repayment_probability"] == 0.8
    assert result["results"][0]["prediction_id"]


def test_score_endpoint_returns_sanitized_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CREDIT_RISK_API_LOG_FILE", str(tmp_path / "api.jsonl"))
    body = request_body()
    body["applications"][0]["features"]["unexpected-sensitive-field"] = "do-not-log"
    with TestClient(create_app(lambda: FixedModel())) as client:
        invalid = client.post("/v1/credit-risk/score", json=body)
    assert invalid.status_code == 422
    assert invalid.json() == {"code": "INVALID_INPUT_SCHEMA"}
    assert "do-not-log" not in invalid.text
    log_content = (tmp_path / "api.jsonl").read_text(encoding="utf-8")
    assert "do-not-log" not in log_content
    assert "request-123" not in log_content

    class BrokenModel(FixedModel):
        def predict_default(self, _applications):
            assert _applications
            raise InferenceFailure

    with TestClient(create_app(lambda: BrokenModel())) as client:
        failed = client.post("/v1/credit-risk/score", json=request_body())
    assert failed.status_code == 500
    assert failed.json() == {"code": "INFERENCE_FAILED"}


def test_score_endpoint_is_unavailable_without_a_validated_model() -> None:
    with TestClient(create_app(lambda: None)) as client:
        response = client.post("/v1/credit-risk/score", json=request_body())

    assert response.status_code == 503
    assert response.json() == {"code": "MODEL_UNAVAILABLE"}


def test_score_schema_rejects_out_of_contract_values() -> None:
    body = request_body()
    body["applications"][0]["features"]["loan_amount"] = 0.0
    with TestClient(create_app(lambda: FixedModel())) as client:
        response = client.post("/v1/credit-risk/score", json=body)

    assert response.status_code == 422
    assert response.json() == {"code": "INVALID_INPUT_SCHEMA"}


def test_score_openapi_contract_is_exposed_and_versioned() -> None:
    with TestClient(create_app(lambda: None)) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "/v1/credit-risk/score" in schema["paths"]
    request_schema = schema["paths"]["/v1/credit-risk/score"]["post"]["requestBody"]
    assert request_schema["content"]["application/json"]["schema"]["$ref"].endswith("/ScoreRequest")
