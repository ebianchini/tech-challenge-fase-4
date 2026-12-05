"""Manual batch DAG. Every task delegates to the same CLI used on the host."""

import os
from datetime import UTC, datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

with DAG(
    dag_id="credit_risk_pipeline",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": int(os.getenv("CREDIT_RISK_TASK_RETRIES", "1")),
        "retry_delay": timedelta(minutes=1),
        "execution_timeout": timedelta(
            minutes=int(os.getenv("CREDIT_RISK_TASK_TIMEOUT_MINUTES", "20"))
        ),
    },
    tags=["credit-risk"],
) as dag:
    tasks = {
        task_id: BashOperator(
            task_id=task_id,
            bash_command=(
                '"${CREDIT_RISK_PYTHON:-/opt/credit-risk-venv/bin/python}" '
                f"-m credit_risk.training.cli {command} "
                '--source "${CREDIT_RISK_SOURCE:-data/raw/loan_dataset_20000.csv}" '
                '--output "${CREDIT_RISK_OUTPUT_ROOT:-/opt/airflow/credit-risk-runs}" '
                '--run-id "$CREDIT_RISK_AIRFLOW_RUN"'
            ),
            cwd=os.getenv("CREDIT_RISK_PROJECT_DIR", "/opt/credit-risk"),
            env={"CREDIT_RISK_AIRFLOW_RUN": "{{ run_id }}", "CREDIT_RISK_EVENT_ORIGIN": "airflow"},
            append_env=True,
            trigger_rule="all_success",
            skip_on_exit_code=None,
            do_xcom_push=False,
        )
        for task_id, command in (
            ("validate_source", "validate-source"),
            ("validate_contract", "validate-contract"),
            ("profile_data", "profile-data"),
            ("create_splits", "create-splits"),
            ("train_baseline", "fit-baseline"),
            ("evaluate_baseline", "evaluate-baseline"),
            ("simulate_data_drift", "simulate-data-drift"),
            ("simulate_concept_drift", "simulate-concept-drift"),
            ("score_scenarios", "score-scenarios"),
            ("generate_drift_reports", "report-drift"),
            ("publish_metrics_and_artifacts", "publish-pipeline"),
        )
    }

    (
        tasks["validate_source"]
        >> tasks["validate_contract"]
        >> tasks["profile_data"]
        >> tasks["create_splits"]
    )
    tasks["create_splits"] >> tasks["train_baseline"] >> tasks["evaluate_baseline"]
    for simulation in ("simulate_data_drift", "simulate_concept_drift"):
        tasks["evaluate_baseline"] >> tasks[simulation] >> tasks["score_scenarios"]
    (
        tasks["score_scenarios"]
        >> tasks["generate_drift_reports"]
        >> tasks["publish_metrics_and_artifacts"]
    )
