set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list

sync:
    uv sync --all-groups

lock-check:
    uv lock --check

test:
    uv run --group training pytest

lint:
    uv run ruff check

format:
    uv run ruff format

api:
    uv run uvicorn credit_risk.api.app:app --host 0.0.0.0 --no-access-log --reload

api-image-smoke:
    docker build --tag credit-risk-api:local .
    uv run --no-default-groups --locked python scripts/smoke_api_container.py

exporter:
    uv run python -m credit_risk.monitoring.exporter --host 0.0.0.0

validate-data:
    uv run --group training credit-risk validate-data

train:
    uv run --group training credit-risk train

dvc-repro:
    uv run --group training dvc repro

simulate-drift:
    uv run --group training credit-risk simulate-drift

detect-drift:
    uv run --group training credit-risk detect-drift

report-drift:
    uv run --group training credit-risk report-drift

publish-drift:
    uv run --group training credit-risk publish-pipeline

dvc-status:
    uv run --group training dvc status

dvc-push:
    uv run --group training dvc push

services-up:
    docker compose up --build --wait

services-up-linux-metrics:
    docker compose --profile linux-metrics up --build --wait

services-status:
    docker compose ps

services-down:
    docker compose down
