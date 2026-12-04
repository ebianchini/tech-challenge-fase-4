"""Verify the Compose stack and host scrapes without launching a pipeline job."""

import base64
import json
import os
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def fetch(url: str, headers: dict | None = None) -> bytes:
    with urlopen(Request(url, headers=headers or {}), timeout=5) as response:
        return response.read()


def prometheus(query: str) -> list:
    request = urlencode({"query": query})
    return json.loads(fetch(f"http://127.0.0.1:9090/api/v1/query?{request}"))["data"]["result"]


def verify() -> None:
    for url in (
        "http://127.0.0.1:8000/health/live",
        "http://127.0.0.1:9100/health/live",
        "http://127.0.0.1:9090/-/ready",
        "http://127.0.0.1:3100/ready",
        "http://127.0.0.1:12345/-/ready",
        "http://127.0.0.1:5000/health",
        "http://127.0.0.1:8080/api/v2/monitor/health",
        "http://127.0.0.1:8088/healthz",
    ):
        fetch(url)

    expected = {"credit-risk-api", "pipeline-exporter", "prometheus", "alloy", "cadvisor"}
    healthy = {sample["metric"]["job"] for sample in prometheus("up == 1")}
    assert expected <= healthy, f"Unhealthy scrape targets: {expected - healthy}"
    assert prometheus('credit_risk_model_ready{model_version="unavailable"} == 0'), (
        "API readiness gauge missing"
    )
    assert prometheus('credit_risk_exporter_source_up{source="local"} == 1'), (
        "Exporter source unavailable"
    )
    assert not prometheus("credit_risk_pipeline_runs_total > 0"), (
        "A pipeline ran during service startup"
    )
    directory = Path(os.environ.get("CREDIT_RISK_EVENTS_DIR", "logs/batch"))
    assert not list(directory.glob("*.jsonl")), "A batch event was created during service startup"

    user = os.environ.get("GRAFANA_ADMIN_USER", "admin")
    token = base64.b64encode(f"{user}:{os.environ['GRAFANA_ADMIN_PASSWORD']}".encode()).decode()
    dashboard = json.loads(
        fetch(
            "http://127.0.0.1:3000/api/dashboards/uid/credit-risk-observability",
            {"Authorization": f"Basic {token}"},
        )
    )
    assert dashboard["dashboard"]["panels"], "Grafana dashboard missing panels"

    query = urlencode({"query": '{job="credit-risk-api"} |= "http_request"', "limit": 1})
    logs = json.loads(fetch(f"http://127.0.0.1:3100/loki/api/v1/query_range?{query}"))
    assert logs["data"]["result"], "Loki has not received API logs from Alloy"


if __name__ == "__main__":
    deadline = time.monotonic() + 90
    while True:
        try:
            verify()
        except (AssertionError, URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
        else:
            print(
                "Compose endpoints, host scrapes, Grafana dashboard and sanitized log flow verified."
            )
            break
