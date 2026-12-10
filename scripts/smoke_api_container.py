"""Verify the API image without mounting a model or exposing request data."""

import json
import os
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from uuid import uuid4

IMAGE = os.getenv("CREDIT_RISK_API_IMAGE", "credit-risk-api:local")


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def get(url: str) -> tuple[int, bytes]:
    try:
        with urlopen(url, timeout=2) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def wait_for_liveness(base_url: str, timeout: float = 45) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            status, body = get(f"{base_url}/health/live")
            if status == 200 and json.loads(body) == {"status": "ok"}:
                return
        except (ConnectionError, TimeoutError, URLError, json.JSONDecodeError):
            pass
        time.sleep(1)
    raise RuntimeError("API image did not become live")


def main() -> None:
    name = f"credit-risk-api-smoke-{uuid4().hex[:12]}"
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    subprocess.run(
        [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--name",
            name,
            "--publish",
            f"127.0.0.1:{port}:8000",
            IMAGE,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        wait_for_liveness(base_url)

        readiness_status, readiness_body = get(f"{base_url}/health/ready")
        if readiness_status != 503 or json.loads(readiness_body) != {"code": "MODEL_UNAVAILABLE"}:
            raise RuntimeError("API image readiness contract failed without a model")

        metrics_status, metrics_body = get(f"{base_url}/metrics")
        if (
            metrics_status != 200
            or b'credit_risk_model_ready{model_version="unavailable"} 0.0' not in metrics_body
        ):
            raise RuntimeError("API image did not expose its not-ready metric")

        uid = subprocess.run(
            ["docker", "exec", name, "id", "-u"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if uid != "10001":
            raise RuntimeError("API image must run as non-root UID 10001")
    finally:
        subprocess.run(
            ["docker", "rm", "--force", name],
            check=False,
            capture_output=True,
            text=True,
        )


if __name__ == "__main__":
    main()
