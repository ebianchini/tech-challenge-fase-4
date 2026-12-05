from pathlib import Path

import pytest
from fixtures.generate_synthetic_loans import write_synthetic_loans


@pytest.fixture(autouse=True)
def isolated_telemetry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CREDIT_RISK_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setenv("CREDIT_RISK_API_LOG_FILE", str(tmp_path / "http.jsonl"))
    monkeypatch.delenv("CREDIT_RISK_EVENTS_S3_BUCKET", raising=False)


@pytest.fixture
def synthetic_loans(tmp_path: Path) -> Path:
    path = tmp_path / "loans.synthetic.csv"
    write_synthetic_loans(path)
    return path
