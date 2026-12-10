import importlib.util
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "smoke_api_container.py"
SPEC = importlib.util.spec_from_file_location("smoke_api_container", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
smoke_api_container = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = smoke_api_container
SPEC.loader.exec_module(smoke_api_container)


def test_wait_for_liveness_retries_connection_reset(monkeypatch) -> None:
    responses = iter(
        [
            ConnectionResetError("connection reset by peer"),
            (200, b'{"status": "ok"}'),
        ]
    )

    def get(_url: str) -> tuple[int, bytes]:
        response = next(responses)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(smoke_api_container, "get", get)
    monkeypatch.setattr(smoke_api_container.time, "monotonic", lambda: 0)
    monkeypatch.setattr(smoke_api_container.time, "sleep", lambda _seconds: None)

    smoke_api_container.wait_for_liveness("http://localhost:8000")
