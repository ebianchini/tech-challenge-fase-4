import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import gettempdir
from typing import TYPE_CHECKING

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


def execute(task: str, run: "PipelineRun", tracking_uri: str | None) -> dict:
    if task in {"validate-contract", "validate-data", "train"}:
        run.validate()
    if task in {"profile-data", "validate-data", "train"}:
        run.profile_data()
    if task in {"create-splits", "train"}:
        run.split()
    if task in {"fit-baseline", "train"}:
        run.fit()
    if task in {"evaluate-baseline", "train"}:
        run.evaluate()
    if task in {"publish-baseline", "publish-pipeline", "train"}:
        from credit_risk.training.tracking import publish

        return {
            "mlflow_run_id": publish(run, tracking_uri, include_drift=task == "publish-pipeline")
        }
    if task.startswith("simulate-"):
        from credit_risk.training.drift import SCENARIOS, simulate

        for scenario in SCENARIOS:
            if task in {"simulate-drift", f"simulate-{scenario}-drift"}:
                simulate(run, scenario)
    if task in {"score-scenarios", "detect-drift", "report-drift"}:
        from credit_risk.training.drift import generate_reports, score_scenarios

        if task in {"score-scenarios", "detect-drift"}:
            score_scenarios(run)
        if task in {"detect-drift", "report-drift"}:
            generate_reports(run)
    return {}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--source", type=Path, default=Path("data/raw/loan_dataset_20000.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/stage1"))
    parser.add_argument("--params", type=Path, default=Path("params.json"))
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
            run = PipelineRun(args.source, output, args.params)
            result = execute(args.task, run, args.tracking_uri)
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
