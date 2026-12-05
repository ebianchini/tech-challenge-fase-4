import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import gettempdir
from typing import TYPE_CHECKING

from credit_risk.monitoring.events import batch_step
from credit_risk.training.artifacts import PipelineError, sha256

if TYPE_CHECKING:
    from credit_risk.training.pipeline import PipelineRun

TASKS = (
    "validate-source",
    "validate-contract",
    "profile-data",
    "validate-data",
    "create-splits",
    "fit-baseline",
    "evaluate-baseline",
    "publish-baseline",
    "train",
    "simulate-data-drift",
    "simulate-concept-drift",
    "simulate-drift",
    "score-scenarios",
    "report-drift",
    "detect-drift",
    "publish-pipeline",
)
DEFAULT_OUTPUT = Path("reports/stage1")


def execute(task: str, run: "PipelineRun", tracking_uri: str | None, drift_config: Path) -> dict:
    def step(name, action, *args, **kwargs):
        with batch_step(name, run.execution):
            return action(*args, **kwargs)

    if task in {"validate-contract", "validate-data", "train"}:
        step("validate_contract", run.validate)
    if task in {"profile-data", "validate-data", "train"}:
        step("profile_data", run.profile_data)
    if task in {"create-splits", "train"}:
        step("create_splits", run.split)
    if task in {"fit-baseline", "train"}:
        step("train_baseline", run.fit)
    if task in {"evaluate-baseline", "train"}:
        step("evaluate_baseline", run.evaluate)
    if task in {"publish-baseline", "train"}:
        from credit_risk.training.tracking import publish

        return {"mlflow_run_id": step("publish_baseline", publish, run, tracking_uri)}
    if task.startswith("simulate-") or task in {
        "score-scenarios",
        "detect-drift",
        "report-drift",
        "publish-pipeline",
    }:
        from credit_risk.training.drift_scenarios import SCENARIOS, DriftRun, simulate

        output = (
            Path("reports/drift")
            if run.output.resolve() == DEFAULT_OUTPUT.resolve()
            else run.output / "drift"
        )
        drift = None

        def drift_step(name, action, *args):
            nonlocal drift
            with batch_step(name, run.execution):
                if drift is None:
                    drift = DriftRun(run, output, drift_config)
                return action(drift, *args)

        if task.startswith("simulate-"):
            for scenario in SCENARIOS:
                if task in {"simulate-drift", f"simulate-{scenario}-drift"}:
                    drift_step(f"simulate_{scenario}_drift", simulate, scenario)
        elif task == "publish-pipeline":
            from credit_risk.training.tracking import publish

            run_id = drift_step(
                "publish_metrics_and_artifacts",
                lambda drift_run: publish(run, tracking_uri, drift=drift_run),
            )
            return {"mlflow_run_id": run_id, "drift_execution": drift.execution}
        else:
            from credit_risk.training.drift import generate_reports, score_scenarios

            if task in {"score-scenarios", "detect-drift"}:
                drift_step("score_scenarios", score_scenarios)
            if task in {"detect-drift", "report-drift"}:
                drift_step("generate_drift_reports", generate_reports)
        return {"drift_execution": drift.execution}
    return {}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--source", type=Path, default=Path("data/raw/loan_dataset_20000.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--params", type=Path, default=Path("params.json"))
    parser.add_argument("--drift-config", type=Path, default=Path("drift.json"))
    parser.add_argument("--tracking-uri")
    parser.add_argument(
        "--run-id", help="Use a separate output directory for this orchestration run"
    )
    args = parser.parse_args(argv)

    from filelock import FileLock

    from credit_risk.training.contracts import ContractError
    from credit_risk.training.pipeline import PipelineRun

    output = args.output / sha256(args.run_id.encode()) if args.run_id is not None else args.output
    lock_id = sha256(os.path.normcase(str(output.resolve())).encode())
    lock_path = Path(gettempdir()) / f"credit-risk-stage-{lock_id}.lock"
    try:
        with FileLock(lock_path, timeout=60):
            if args.task in {"validate-source", "validate-data", "train"}:
                with batch_step("validate_source"):
                    run = PipelineRun(args.source, output, args.params)
            else:
                try:
                    run = PipelineRun(args.source, output, args.params)
                except (OSError, PipelineError, ValueError):
                    with batch_step("validate_source"):
                        raise
            result = execute(args.task, run, args.tracking_uri, args.drift_config)
    except ContractError as error:
        print(
            json.dumps(
                {"code": "INVALID_DATA_CONTRACT", "violations": error.violations}, sort_keys=True
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    except PipelineError as error:
        print(json.dumps({"code": "PIPELINE_ERROR", "message": str(error)}), file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as error:  # noqa: BLE001 - sanitize third-party errors at the CLI boundary.
        print(json.dumps({"code": "PIPELINE_ERROR", "type": type(error).__name__}), file=sys.stderr)
        raise SystemExit(1) from None

    print(
        json.dumps(
            {"task": args.task, "status": "ok", "execution": run.execution, **result},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
