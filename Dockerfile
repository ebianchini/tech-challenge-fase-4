FROM python:3.12.16-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.11.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src/ ./src/
RUN uv sync --frozen --no-default-groups --no-editable

FROM python:3.12.16-slim AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    CREDIT_RISK_API_LOG_FILE="-" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app app \
    && mkdir -p /mlflow \
    && chown -R app:app /app /mlflow

COPY --from=build --chown=app:app /opt/venv /opt/venv
COPY --from=build --chown=app:app /app/src /app/src

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2)"]
CMD ["uvicorn", "credit_risk.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
