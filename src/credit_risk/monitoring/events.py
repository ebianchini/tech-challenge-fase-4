"""Bounded operational events shared by batch jobs and the scrape exporter."""

import json
import math
import os
import re
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
from uuid import uuid4

STAGES = (
    "validate_source",
    "validate_contract",
    "profile_data",
    "create_splits",
    "train_baseline",
    "evaluate_baseline",
    "simulate_data_drift",
    "simulate_concept_drift",
    "score_scenarios",
    "generate_drift_reports",
    "publish_baseline",
    "publish_metrics_and_artifacts",
)
RULES = frozenset(
    {
        "duplicate_columns",
        "extra_columns",
        "required_column",
        "invalid_csv",
        "invalid_record_width",
        "invalid_type",
        "duplicate_rows",
        "nonempty_batch",
        "not_nullable",
        "greater_than",
        "greater_than_or_equal_to",
        "isin",
        "finite",
        "dtype",
        "str_matches",
        "column_in_schema",
        "column_in_dataframe",
        "dataframe_column_labels_unique",
        "other",
    }
)
SCORING_ERRORS = ("invalid_features", "invalid_probability", "inference_failed")
INFERENCE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
SCENARIOS = ("data", "concept")
CHECK_RESULTS = ("stable", "exploratory_signal", "reviewed_signal")
DRIFT_PERIODS = ("T0", "T1", "T2")
DRIFT_TREND_MAXIMA = {
    "default_prevalence": 1,
    "unemployed_fraction": 1,
    "pr_auc": 1,
    "income_psi_max": 2**53,
}
EVENT_LIMIT = 16_384
DEFAULT_EVENTS = Path("logs/batch")
HASH = re.compile(r"[0-9a-f]{64}")
EVENT_ID = re.compile(r"[0-9a-f]{32}")


def events_path() -> Path:
    return Path(os.getenv("CREDIT_RISK_EVENTS_DIR", str(DEFAULT_EVENTS)))


@dataclass
class Observation:
    rows_read: int = 0
    rows_accepted: int = 0
    rows_rejected: int = 0
    contract: Counter = field(default_factory=Counter)
    scoring: Counter = field(default_factory=Counter)
    inference: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    drift_trend: dict = field(default_factory=dict)
    model_version: str | None = None


current: ContextVar[Observation | None] = ContextVar("batch_observation", default=None)
_timestamp_lock = Lock()
_last_timestamp: datetime | None = None


def completion_timestamp() -> str:
    global _last_timestamp
    with _timestamp_lock:
        timestamp = datetime.now(UTC)
        # Several completions can fall within one tick of the host wall clock.
        if _last_timestamp is not None and timestamp <= _last_timestamp:
            timestamp = _last_timestamp + timedelta(microseconds=1)
        _last_timestamp = timestamp
    return timestamp.isoformat(timespec="microseconds")


def record_rows(rows: int) -> None:
    if (observation := current.get()) is not None:
        observation.rows_read = rows
        observation.rows_accepted = rows


def record_contract_failure(violations: dict, rows: int | None) -> None:
    if (observation := current.get()) is not None:
        for key, count in violations.items():
            rule = key.rsplit(".", 1)[-1]
            observation.contract[rule if rule in RULES else "other"] += count
        if rows is not None:
            observation.rows_read = rows
            observation.rows_accepted = 0
            observation.rows_rejected = rows


def record_scoring_failure(error_type: str) -> None:
    if (observation := current.get()) is not None:
        observation.scoring[error_type] += 1


def record_inference(version: str, seconds: float) -> None:
    if (observation := current.get()) is not None:
        summary = observation.inference.setdefault(
            version, {"sum": 0.0, "buckets": [0] * (len(INFERENCE_BUCKETS) + 1)}
        )
        summary["sum"] += seconds
        summary["buckets"][bisect_left(INFERENCE_BUCKETS, seconds)] += 1


def record_drift(
    scenario: str, checks: Counter, *, trend: dict[str, dict[str, float]] | None = None
) -> None:
    if (observation := current.get()) is not None:
        observation.drift[scenario] = dict(checks)
        if trend is not None:
            observation.drift_trend[scenario] = trend


def record_model(version: str) -> None:
    if (observation := current.get()) is not None:
        observation.model_version = version


def counts_valid(counts: object, allowed: set | frozenset | tuple) -> bool:
    return (
        isinstance(counts, dict)
        and set(counts).issubset(allowed)
        and all(type(value) is int and 0 <= value < 2**53 for value in counts.values())
    )


def inference_valid(values: object) -> bool:
    if not isinstance(values, dict) or len(values) > 2:
        return False
    for version, summary in values.items():
        if (
            not HASH.fullmatch(version)
            or not isinstance(summary, dict)
            or set(summary) != {"sum", "buckets"}
        ):
            return False
        seconds, buckets = summary["sum"], summary["buckets"]
        if (
            type(seconds) not in (int, float)
            or not 0 <= seconds < 2**53
            or not isinstance(buckets, list)
            or len(buckets) != len(INFERENCE_BUCKETS) + 1
            or any(type(count) is not int or not 0 <= count < 2**53 for count in buckets)
        ):
            return False
    return True


def drift_trend_valid(trend: object) -> bool:
    if not isinstance(trend, dict) or not trend or not set(trend).issubset(SCENARIOS):
        return False
    for periods in trend.values():
        if not isinstance(periods, dict) or set(periods) != set(DRIFT_PERIODS):
            return False
        for metrics in periods.values():
            if not isinstance(metrics, dict) or set(metrics) != set(DRIFT_TREND_MAXIMA):
                return False
            for name, value in metrics.items():
                if type(value) not in (int, float) or not 0 <= value <= DRIFT_TREND_MAXIMA[name]:
                    return False
    return True


def decode_event(payload: bytes, event_id: str) -> dict:
    if len(payload) > EVENT_LIMIT or not EVENT_ID.fullmatch(event_id):
        raise ValueError("Invalid batch event size or identifier")
    try:
        event = json.loads(payload)
    except RecursionError:
        raise ValueError("Invalid batch event nesting") from None
    if not isinstance(event, dict):
        raise TypeError("Batch events must be JSON objects")
    fields = {
        "schema",
        "event",
        "event_id",
        "timestamp",
        "stage",
        "status",
        "origin",
        "execution",
        "duration_seconds",
        "rows",
        "contract",
        "scoring",
        "inference",
        "drift",
        "model_version",
    }
    if event.get("schema") == 2:
        fields.add("drift_trend")
    if set(event) != fields:
        raise ValueError("Invalid batch event fields")
    duration = event["duration_seconds"]
    timestamp = datetime.fromisoformat(event["timestamp"])
    rows = event["rows"]
    if (
        type(event["schema"]) is not int
        or event["schema"] not in (1, 2)
        or event["event"] != "pipeline_stage"
        or event["event_id"] != event_id
        or event["stage"] not in STAGES
        or event["status"] not in ("success", "failure")
        or event["origin"] not in ("host", "airflow")
        or timestamp.utcoffset() != UTC.utcoffset(None)
        or type(duration) not in (int, float)
        or not 0 <= duration < 2**53
        or not math.isfinite(duration)
        or any(
            value is not None and (not isinstance(value, str) or not HASH.fullmatch(value))
            for value in (event["execution"], event["model_version"])
        )
        or not counts_valid(rows, ("read", "accepted", "rejected"))
        or set(rows) != {"read", "accepted", "rejected"}
        or rows["accepted"] + rows["rejected"] > rows["read"]
        or not counts_valid(event["contract"], RULES)
        or not counts_valid(event["scoring"], SCORING_ERRORS)
        or not inference_valid(event["inference"])
        or not isinstance(event["drift"], dict)
        or not set(event["drift"]).issubset(SCENARIOS)
        or any(not counts_valid(checks, CHECK_RESULTS) for checks in event["drift"].values())
        or (
            event["schema"] == 2
            and (
                event["stage"] != "generate_drift_reports"
                or event["status"] != "success"
                or not drift_trend_valid(event["drift_trend"])
                or not set(event["drift_trend"]).issubset(event["drift"])
            )
        )
    ):
        raise ValueError("Invalid batch event values")
    return event


def _emit(
    stage: str, status: str, execution: str | None, start: float, observation: Observation
) -> None:
    from credit_risk.monitoring.s3_events import S3Events

    event_id = uuid4().hex
    event = {
        "schema": 1,
        "event": "pipeline_stage",
        "event_id": event_id,
        "timestamp": completion_timestamp(),
        "stage": stage,
        "status": status,
        "origin": "airflow" if os.getenv("CREDIT_RISK_EVENT_ORIGIN") == "airflow" else "host",
        "execution": execution,
        "duration_seconds": round(perf_counter() - start, 6),
        "rows": {
            "read": observation.rows_read,
            "accepted": observation.rows_accepted,
            "rejected": observation.rows_rejected,
        },
        "contract": observation.contract,
        "scoring": observation.scoring,
        "inference": observation.inference,
        "drift": observation.drift,
        "model_version": observation.model_version,
    }
    if status == "success" and observation.drift_trend:
        event.update(schema=2, drift_trend=observation.drift_trend)
    payload = (json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n").encode()
    decode_event(payload, event_id)
    directory = events_path()
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(payload)
            temporary.close()
            os.replace(staging, directory / f"{event_id}.jsonl")
        finally:
            staging.unlink(missing_ok=True)
    if (s3 := S3Events.from_environment()) is not None:
        print(payload.decode().rstrip(), flush=True)
        s3.publish(event_id, payload)


@contextmanager
def batch_step(stage: str, execution: str | None = None) -> Iterator[None]:
    observation = Observation()
    token = current.set(observation)
    start = perf_counter()
    status = "failure"
    try:
        yield
        status = "success"
    finally:
        current.reset(token)
        try:
            _emit(stage, status, execution, start, observation)
        except Exception:  # noqa: BLE001 - Preserve the original failure and suppress transport details.
            if status == "success":
                raise RuntimeError("Batch telemetry could not be persisted or published") from None
            print(json.dumps({"event": "batch_telemetry_error", "stage": stage}), file=sys.stderr)
