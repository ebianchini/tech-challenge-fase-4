"""Persistent pull exporter. JSONL producers and Prometheus run independently."""

import argparse
import json
import os
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import asynccontextmanager, closing
from datetime import datetime
from itertools import accumulate
from pathlib import Path
from threading import Event, Thread

import uvicorn
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily

from credit_risk.monitoring.events import (
    EVENT_ID,
    EVENT_LIMIT,
    INFERENCE_BUCKETS,
    RULES,
    SCENARIOS,
    SCORING_ERRORS,
    decode_event,
    events_path,
)
from credit_risk.monitoring.s3_events import S3Events

DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200)
TREND_METRICS = {
    "default_prevalence": "Default label fraction in the latest synthetic drift analysis.",
    "unemployed_fraction": "Unemployed row fraction in the latest synthetic drift analysis.",
    "pr_auc": "Default PR-AUC in the latest synthetic drift analysis.",
    "income_psi_max": "Largest income PSI relative to T0 in the latest synthetic drift analysis.",
}


class EventStore:
    def __init__(self, directory: Path, database: Path):
        self.directory = directory
        self.database = database
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )

    def refresh(self, remote: S3Events | None = None) -> dict[str, bool]:
        with closing(sqlite3.connect(self.database)) as connection:
            seen = {row[0] for row in connection.execute("SELECT event_id FROM events")}
            health = {"local": True}
            try:
                for path in self.directory.iterdir():
                    if (
                        path.suffix.lower() != ".jsonl"
                        or path.stem in seen
                        or not EVENT_ID.fullmatch(path.stem)
                    ):
                        continue
                    try:
                        with path.open("rb") as stream:
                            self._insert(connection, path.stem, stream.read(EVENT_LIMIT + 1))
                    except (OSError, TypeError, ValueError):
                        health["local"] = False
                    else:
                        seen.add(path.stem)
            except OSError:
                health["local"] = False
            if remote is not None:
                health["s3"] = True
                try:
                    for event_id in remote.list_events():
                        if event_id not in seen:
                            try:
                                self._insert(connection, event_id, remote.read(event_id))
                            except (TypeError, ValueError):
                                health["s3"] = False
                            else:
                                seen.add(event_id)
                except Exception:  # noqa: BLE001 - Keep the last good local state during an S3 failure.
                    health["s3"] = False
        return health

    @staticmethod
    def _insert(connection: sqlite3.Connection, event_id: str, payload: bytes) -> None:
        event = decode_event(payload, event_id)
        with connection:
            connection.execute(
                "INSERT OR IGNORE INTO events VALUES (?, ?)", (event_id, json.dumps(event))
            )

    def events(self):
        with closing(sqlite3.connect(self.database)) as connection:
            for (body,) in connection.execute("SELECT body FROM events"):
                yield json.loads(body)


class BatchCollector:
    def __init__(self, store: EventStore):
        self.store = store
        self.source_health: dict[str, bool] = {"local": False}

    def collect(self):
        runs, rows, rules, scoring, drift = (Counter() for _ in range(5))
        duration_times = defaultdict(float)
        duration_buckets = defaultdict(Counter)
        latest = {}
        model = None
        trend = None
        inference_times = defaultdict(float)
        inference_buckets = defaultdict(Counter)
        for event in self.store.events():
            stage, status = event["stage"], event["status"]
            timestamp = datetime.fromisoformat(event["timestamp"]).timestamp()
            order = (timestamp, event["event_id"])
            runs[stage, status] += 1
            duration = event["duration_seconds"]
            duration_times[stage] += duration
            duration_buckets[stage][bisect_left(DURATION_BUCKETS, duration)] += 1
            for kind, count in event["rows"].items():
                rows[stage, kind] += count
            rules.update(event["contract"])
            scoring.update(event["scoring"])
            for version, summary in event["inference"].items():
                inference_times[version] += summary["sum"]
                inference_buckets[version].update(dict(enumerate(summary["buckets"])))
            for scenario, checks in event["drift"].items():
                for result, count in checks.items():
                    drift[scenario, scenario, result] += count
            if "drift_trend" in event and (trend is None or order > trend[0]):
                trend = (order, event["drift_trend"])
            if stage not in latest or order > latest[stage][0]:
                latest[stage] = (order, status == "success")
            if event["model_version"] and (model is None or order > model[0]):
                model = (order, event["model_version"])

        yield counter("pipeline_runs", "Completed batch stage attempts.", ["stage", "status"], runs)
        yield counter(
            "pipeline_rows",
            "Rows processed by batch stage and outcome.",
            ["stage", "outcome"],
            rows,
        )
        yield counter(
            "data_contract_failures",
            "Reported contract violations by rule.",
            ["rule"],
            {(r,): rules[r] for r in sorted(RULES)},
        )
        yield counter(
            "inference_errors",
            "Batch scoring errors by type.",
            ["error_type"],
            {(r,): scoring[r] for r in SCORING_ERRORS},
        )
        yield counter(
            "drift_checks",
            "Synthetic drift comparisons by result.",
            ["scenario", "drift_type", "status"],
            drift,
        )
        yield counter(
            "drift_alerts",
            "Operational alerts from observed data; synthetic checks are excluded.",
            ["scenario", "drift_type"],
            {(s, s): 0 for s in SCENARIOS},
        )
        if trend is not None:
            for name, help_text in TREND_METRICS.items():
                metric = GaugeMetricFamily(
                    f"credit_risk_drift_{name}", help_text, labels=["scenario", "period"]
                )
                for scenario, periods in trend[1].items():
                    for period, values in periods.items():
                        metric.add_metric([scenario, period], values[name])
                yield metric

        latency = HistogramMetricFamily(
            "credit_risk_pipeline_duration_seconds",
            "Batch stage wall time in seconds.",
            labels=["stage"],
        )
        for stage, counts in duration_buckets.items():
            latency.add_metric(
                [stage], histogram_buckets(DURATION_BUCKETS, counts), duration_times[stage]
            )
        yield latency

        success = GaugeMetricFamily(
            "credit_risk_pipeline_last_success",
            "Whether the last stage attempt succeeded.",
            labels=["stage"],
        )
        completed = GaugeMetricFamily(
            "credit_risk_pipeline_last_completion_timestamp_seconds",
            "Time of the last completed stage attempt.",
            labels=["stage"],
        )
        for stage, ((timestamp, _), succeeded) in latest.items():
            success.add_metric([stage], int(succeeded))
            completed.add_metric([stage], timestamp)
        yield success
        yield completed

        version = GaugeMetricFamily(
            "credit_risk_batch_model_info",
            "Most recent baseline model fingerprint.",
            labels=["model_version"],
        )
        if model is not None:
            version.add_metric([model[1]], 1)
        yield version
        inference = HistogramMetricFamily(
            "credit_risk_inference_duration_seconds",
            "Batch model inference duration per call in seconds.",
            labels=["model_version"],
        )
        if model is not None and model[1] in inference_times:
            active = model[1]
            inference.add_metric(
                [active],
                histogram_buckets(INFERENCE_BUCKETS, inference_buckets[active]),
                inference_times[active],
            )
        yield inference
        health = GaugeMetricFamily(
            "credit_risk_exporter_source_up",
            "Whether the last summary ingestion pass succeeded.",
            labels=["source"],
        )
        for source, healthy in self.source_health.items():
            health.add_metric([source], int(healthy))
        yield health


def histogram_buckets(bounds: tuple, counts: Counter) -> list[tuple[str, int]]:
    totals = accumulate(counts[index] for index in range(len(bounds) + 1))
    return list(zip([*(str(bound) for bound in bounds), "+Inf"], totals, strict=True))


def counter(name: str, help_text: str, labels: list[str], counts: dict) -> CounterMetricFamily:
    metric = CounterMetricFamily(f"credit_risk_{name}", help_text, labels=labels)
    for values, count in counts.items():
        metric.add_metric(list(values), count)
    return metric


def create_app(
    store: EventStore, *, remote: S3Events | None = None, poll_seconds: float = 5
) -> FastAPI:
    collector = BatchCollector(store)
    registry = CollectorRegistry()
    registry.register(collector)

    @asynccontextmanager
    async def lifespan(_app):
        stop = Event()

        def poll():
            while not stop.is_set():
                try:
                    collector.source_health = store.refresh(remote)
                except (sqlite3.Error, OSError):
                    collector.source_health = dict.fromkeys(collector.source_health, False)
                stop.wait(poll_seconds)

        thread = Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health/live")
    def health():
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument(
        "--state",
        type=Path,
        default=Path(os.getenv("CREDIT_RISK_EXPORTER_STATE", "logs/exporter/events.sqlite3")),
    )
    args = parser.parse_args()
    app = create_app(EventStore(events_path(), args.state), remote=S3Events.from_environment())
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
