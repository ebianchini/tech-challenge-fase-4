"""Atomic artifact writes and identifiers used across pipeline entry points."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


class PipelineError(RuntimeError):
    """An actionable pipeline failure with a message safe for logs."""


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    write_bytes(path, json_bytes(value))
