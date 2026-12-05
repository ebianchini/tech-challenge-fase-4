import json
from collections import Counter
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from credit_risk.monitoring import events
from credit_risk.monitoring.events import (
    batch_step,
    record_drift,
    record_inference,
    record_model,
    record_scoring_failure,
)
from credit_risk.monitoring.exporter import EventStore, create_app
from credit_risk.monitoring.s3_events import S3Events
from credit_risk.training.cli import main

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def sample(exposition: str, name: str, labels: dict) -> float:
    return next(
        point.value
        for family in text_string_to_metric_families(exposition)
        for point in family.samples
        if point.name == name and point.labels == labels
    )


def test_real_cli_events_survive_exporter_restart_and_block_invalid_batch(tmp_path: Path) -> None:
    output = tmp_path / "result"
    main(["validate-data", "--source", str(FIXTURES / "loans_valid.csv"), "--output", str(output)])
    with pytest.raises(SystemExit) as blocked:
        main(
            [
                "validate-data",
                "--source",
                str(FIXTURES / "loans_invalid.csv"),
                "--output",
                str(output),
            ]
        )
    assert blocked.value.code == 2
    directory = tmp_path / "events"
    store = EventStore(directory, tmp_path / "state.db")
    assert store.refresh() == {"local": True}

    files = list(directory.glob("*.jsonl"))
    assert len(files) == 5
    assert store.refresh() == {"local": True}
    for file in files:
        file.unlink()
    restarted = EventStore(directory, store.database)
    assert restarted.refresh() == {"local": True}
    with TestClient(create_app(restarted)) as client:
        assert client.get("/health/live").status_code == 200
        metrics = client.get("/metrics").text
    assert (
        sample(
            metrics,
            "credit_risk_pipeline_runs_total",
            {"stage": "validate_contract", "status": "failure"},
        )
        == 1
    )
    assert (
        sample(
            metrics,
            "credit_risk_pipeline_runs_total",
            {"stage": "validate_contract", "status": "success"},
        )
        == 1
    )
    assert (
        sample(
            metrics,
            "credit_risk_pipeline_rows_total",
            {"stage": "validate_contract", "outcome": "rejected"},
        )
        == 4
    )
    assert (
        sample(
            metrics,
            "credit_risk_pipeline_rows_total",
            {"stage": "validate_contract", "outcome": "accepted"},
        )
        == 3
    )
    assert (
        sample(metrics, "credit_risk_data_contract_failures_total", {"rule": "not_nullable"}) == 2
    )
    assert (
        sample(
            metrics, "credit_risk_pipeline_duration_seconds_count", {"stage": "validate_contract"}
        )
        == 2
    )
    assert sample(metrics, "credit_risk_pipeline_last_success", {"stage": "validate_contract"}) == 0
    assert all(file.stem not in metrics for file in files)
    assert "loans_invalid" not in metrics and "annual_income" not in metrics


def test_model_and_drift_metrics_are_bounded(tmp_path: Path, monkeypatch) -> None:
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, tzinfo=UTC)

    monkeypatch.setattr(events, "datetime", FixedClock)
    monkeypatch.setattr(events, "_last_timestamp", None)
    with batch_step("train_baseline"):
        record_model("a" * 64)
    with batch_step("train_baseline"):
        record_model("b" * 64)
    with batch_step("score_scenarios"):
        record_inference("b" * 64, 0.2)
        record_scoring_failure("invalid_probability")
    with batch_step("generate_drift_reports"):
        record_drift("data", Counter(exploratory_signal=3, stable=1))

    directory = tmp_path / "events"
    untrusted = json.loads(next(directory.glob("*.jsonl")).read_bytes())
    untrusted["event_id"] = uuid4().hex
    untrusted["scoring"]["customer-identifier"] = 19
    (directory / f"{untrusted['event_id']}.jsonl").write_text(
        json.dumps(untrusted), encoding="utf-8"
    )
    store = EventStore(directory, tmp_path / "state.db")
    assert store.refresh() == {"local": False}
    assert len({event["timestamp"] for event in store.events()}) == 4
    with TestClient(create_app(store)) as client:
        metrics = client.get("/metrics").text
    assert (
        sample(metrics, "credit_risk_inference_duration_seconds_count", {"model_version": "b" * 64})
        == 1
    )
    assert (
        sample(metrics, "credit_risk_inference_errors_total", {"error_type": "invalid_probability"})
        == 1
    )
    assert (
        sample(
            metrics,
            "credit_risk_drift_checks_total",
            {"scenario": "data", "drift_type": "data", "status": "exploratory_signal"},
        )
        == 3
    )
    assert (
        sample(
            metrics, "credit_risk_drift_alerts_total", {"scenario": "data", "drift_type": "data"}
        )
        == 0
    )
    assert "a" * 64 not in metrics and "customer-identifier" not in metrics


def test_drift_trend_survives_restart_and_ignores_partial_report(tmp_path: Path) -> None:
    trend = {
        period: {
            "default_prevalence": prevalence,
            "unemployed_fraction": 0.05,
            "pr_auc": 0.4,
            "income_psi_max": 0.0,
        }
        for period, prevalence in zip(("T0", "T1", "T2"), (0.2, 0.25, 0.3), strict=True)
    }
    with batch_step("generate_drift_reports"):
        record_drift("concept", Counter(stable=3))  # Event from a worker using the old schema.
    with batch_step("generate_drift_reports"):
        record_drift("concept", Counter(exploratory_signal=4), trend=trend)
    with pytest.raises(RuntimeError), batch_step("generate_drift_reports"):
        record_drift("data", Counter(exploratory_signal=4), trend=trend)
        raise RuntimeError

    directory = tmp_path / "events"
    store = EventStore(directory, tmp_path / "state.db")
    assert store.refresh() == {"local": True}
    assert sorted(event["schema"] for event in store.events()) == [1, 1, 2]
    for file in directory.glob("*.jsonl"):
        file.unlink()
    with TestClient(create_app(EventStore(directory, store.database))) as client:
        metrics = client.get("/metrics").text
    for period, values in trend.items():
        for name, value in values.items():
            assert (
                sample(
                    metrics, f"credit_risk_drift_{name}", {"scenario": "concept", "period": period}
                )
                == value
            )
    assert 'credit_risk_drift_pr_auc{period="T0",scenario="data"}' not in metrics
    assert (
        sample(
            metrics,
            "credit_risk_drift_checks_total",
            {"scenario": "concept", "drift_type": "concept", "status": "stable"},
        )
        == 3
    )


def test_exporter_survives_a_corrupt_event_and_reports_source_health(tmp_path: Path) -> None:
    directory = tmp_path / "events"
    store = EventStore(directory, tmp_path / "state.db")
    corrupt = directory / f"{uuid4().hex}.jsonl"
    corrupt.write_bytes(b"[" * 2_000 + b"]" * 2_000)
    with batch_step("validate_source"):
        pass
    assert store.refresh() == {"local": False}
    assert len(list(store.events())) == 1
    corrupt.unlink()
    assert store.refresh() == {"local": True}
    directory.rename(tmp_path / "unavailable")
    assert store.refresh() == {"local": False}
    assert len(list(store.events())) == 1


def test_s3_replay_reuses_the_local_event_identity(tmp_path: Path) -> None:
    class FakeS3:
        def __init__(self):
            self.objects = {}
            self.gets = 0

        def put_object(self, *, Bucket, Key, Body, ContentType):
            assert ContentType == "application/x-ndjson"
            self.objects[Bucket, Key] = Body

        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return self

        def paginate(self, *, Bucket, Prefix):
            return [
                {
                    "Contents": [
                        {"Key": key}
                        for bucket, key in self.objects
                        if bucket == Bucket and key.startswith(Prefix)
                    ]
                }
            ]

        def get_object(self, *, Bucket, Key):
            self.gets += 1
            return {"Body": BytesIO(self.objects[Bucket, Key])}

    with batch_step("validate_source"):
        pass
    directory = tmp_path / "events"
    path = next(directory.glob("*.jsonl"))
    transport = S3Events(FakeS3(), "example-bucket", "credit-risk/batch")
    transport.publish(path.stem, path.read_bytes())
    empty = EventStore(tmp_path / "remote-only", tmp_path / "remote.db")
    assert empty.refresh(transport) == {"local": True, "s3": True}
    assert empty.refresh(transport) == {"local": True, "s3": True}
    local = EventStore(directory, tmp_path / "local.db")
    assert local.refresh(transport) == {"local": True, "s3": True}
    assert len(list(empty.events())) == len(list(local.events())) == transport.client.gets == 1
