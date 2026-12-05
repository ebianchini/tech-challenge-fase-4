"""Verify Compose startup or explicitly exercise an invalid fixture through the scheduler."""

import argparse
import base64
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

DAG = "credit_risk_pipeline"


def fetch(url: str, headers: dict | None = None) -> bytes:
    with urlopen(Request(url, headers=headers or {}), timeout=5) as response:
        return response.read()


def prometheus(query: str) -> list:
    request = urlencode({"query": query})
    return json.loads(fetch(f"http://127.0.0.1:9090/api/v1/query?{request}"))["data"]["result"]


def loki_lines(query: str) -> list[str]:
    request = urlencode({"query": query, "limit": 20})
    streams = json.loads(fetch(f"http://127.0.0.1:3100/loki/api/v1/query_range?{request}"))
    return [line for stream in streams["data"]["result"] for _, line in stream["values"]]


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
    for metric in (
        "container_cpu_usage_seconds_total",
        "container_memory_working_set_bytes",
        "container_start_time_seconds",
    ):
        assert prometheus(
            f'{metric}{{job="cadvisor",container_label_com_docker_compose_service="prometheus"}}'
        ), f"cAdvisor did not collect {metric} from the Prometheus container"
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

    assert loki_lines('{job="credit-risk-api"} |= "http_request"'), (
        "Loki has not received API logs from Alloy"
    )


def airflow(*arguments: str) -> list[dict]:
    result = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "-e",
            "AIRFLOW__LOGGING__LOGGING_LEVEL=ERROR",
            "airflow",
            "airflow",
            *arguments,
            "-o",
            "json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    return json.loads(result.stdout)


def verify_airflow_contract_failure() -> None:
    def dag_loaded() -> None:
        assert airflow("dags", "list-import-errors") == [], "The DAG has import errors"
        assert {"dag_id": DAG} in airflow("dags", "list", "--columns", "dag_id"), (
            "The scheduler has not loaded the DAG"
        )

    wait_for(dag_loaded, 90)
    run_id = f"ci-contract-{uuid4().hex}"
    airflow("dags", "unpause", "--yes", DAG)
    airflow("dags", "trigger", "--run-id", run_id, DAG)

    def failed_as_expected() -> None:
        states = {
            task["task_id"]: task["state"]
            for task in airflow("tasks", "states-for-dag-run", DAG, run_id)
        }
        assert states.pop("validate_source", None) == "success", states
        assert states.pop("validate_contract", None) == "failed", states
        assert len(states) == 9 and set(states.values()) == {"upstream_failed"}, states

    def observed_failure() -> None:
        assert prometheus(
            'credit_risk_pipeline_runs_total{stage="validate_contract",status="failure"} == 1'
        ), "Prometheus did not scrape the contract failure"
        assert prometheus(
            'ALERTS{alertname="CreditRiskIngestaoFalhou",stage="validate_contract",'
            'alertstate="firing"} == 1'
        ), "The ingestion alert did not fire"
        assert loki_lines(
            '{job="credit-risk-pipeline"} | json | origin="airflow" '
            '| stage="validate_contract" | status="failure"'
        ), "Loki did not receive the batch contract failure"
        native = [json.loads(line) for line in loki_lines('{job="airflow"}')]
        assert native and all(
            set(line) == {"event", "level"} and line["event"] == "airflow_task_log"
            for line in native
        ), "Loki did not receive sanitized Airflow task logs"

    wait_for(failed_as_expected, 180)
    wait_for(observed_failure, 120)


def wait_for(check: Callable[[], None], timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            check()
        except (AssertionError, URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
        else:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invalid-airflow-run", action="store_true")
    if parser.parse_args().invalid_airflow_run:
        verify_airflow_contract_failure()
        print("Airflow blocked downstream tasks and exposed the sanitized contract failure.")
    else:
        wait_for(verify, 90)
        print("Compose health, host scrapes, cAdvisor, Grafana and API logs verified.")
