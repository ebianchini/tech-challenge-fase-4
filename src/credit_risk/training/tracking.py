"""Publish evaluated models as MLflow Tracking artifacts in an exploratory experiment."""

import os
from pathlib import Path
from tempfile import gettempdir

from filelock import FileLock
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from credit_risk.training.artifacts import PipelineError, json_bytes, sha256
from credit_risk.training.pipeline import PipelineRun

EXPERIMENT = "credit-risk-stage1"
LOCAL_TRACKING = Path(".mlflow")


def publish(run: PipelineRun, tracking_uri: str | None, *, include_drift: bool) -> str:
    run.load("contract.json")
    evaluation = run.load("evaluation.json")
    manifest, _ = run.model_bundle()
    models = manifest["models"]
    if models != evaluation["models"]:
        raise PipelineError("Evaluation refers to a different model artifact")
    files = [
        "contract.json",
        "profile.json",
        "splits.json",
        "fit/models.json",
        "fit/pipelines.zip",
        "evaluation.json",
    ]
    metrics = {
        f"{split}.{model}.{metric}": value
        for split, results in evaluation["results"].items()
        for model, report in results.items()
        for metric, value in report["metrics"].items()
    }

    if include_drift:
        for scenario in ("data", "concept"):
            path = f"drift/{scenario}"
            scores = run.load(f"{path}/scores.json")
            if (
                scores["model"] != models["logistic"]
                or run.load(f"{path}/tests.json")["model"] != models["logistic"]
            ):
                raise PipelineError("Drift outputs refer to a different model artifact")
            files.extend(
                f"{path}/{name}" for name in ("scenario.json", "scores.json", "tests.json")
            )
            files.extend(
                f"{path}/{period}-vs-{reference}.html"
                for period in ("T1", "T2")
                for reference in ("train", "T0")
            )
            for period, results in scores["results"].items():
                prefix = f"drift.{scenario}.{period}"
                metrics[f"{prefix}.default_prevalence"] = results["default_prevalence"]
                metrics.update(
                    {
                        f"{prefix}.{metric}": value
                        for metric, value in results["evaluation"]["metrics"].items()
                    }
                )

    key = sha256(
        json_bytes(
            {
                "execution": run.execution,
                "models": models,
                "metrics": metrics,
                "drift": include_drift,
            }
        )
    )
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    artifact_location = None
    if not uri:
        LOCAL_TRACKING.mkdir(exist_ok=True)
        uri = f"sqlite:///{(LOCAL_TRACKING / 'tracking.db').resolve().as_posix()}"
        artifact_location = (LOCAL_TRACKING / "artifacts" / EXPERIMENT).resolve().as_uri()

    lock_path = Path(gettempdir()) / f"credit-risk-mlflow-{sha256(uri.encode())}.lock"
    with FileLock(lock_path, timeout=60):
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(EXPERIMENT, artifact_location=artifact_location)
        )
        matches = client.search_runs(
            [experiment_id], filter_string=f"tags.publication_key = '{key}'", max_results=1
        )
        if matches:
            record = matches[0]
        else:
            record = client.create_run(
                experiment_id,
                run_name=f"baseline-{run.execution[:12]}",
                tags={
                    "publication_key": key,
                    "execution": run.execution,
                    "source_sha256": run.lineage["source"]["sha256"],
                    "dvc_pointer": run.lineage["source"]["dvc_pointer"]
                    or "unversioned_alternate_input",
                    "schema_version": run.lineage["schema"]["version"],
                    "training_source_sha256": run.lineage["code"]["training_source_sha256"],
                    "git_commit": run.lineage["git_commit"] or "unavailable",
                    "model_fingerprint": models["logistic"],
                    "model_registry_status": "exploratory_only_gates_pending",
                },
            )
        run_id = record.info.run_id
        if record.info.status != "FINISHED":
            client.log_batch(
                run_id,
                metrics=[
                    Metric(name, value, record.info.start_time, 0)
                    for name, value in metrics.items()
                    if value is not None
                ],
                params=[Param(name, str(value)) for name, value in run.params.items()]
                + [
                    Param(f"{model}.{name}", str(value))
                    for model, params in manifest["classifiers"].items()
                    for name, value in params.items()
                ],
            )
            for name in files:
                artifact = Path(name)
                parent = artifact.parent.as_posix() if artifact.parent != Path(".") else None
                client.log_artifact(run_id, str(run.output / artifact), artifact_path=parent)
            client.set_terminated(run_id)

    receipt = "drift/publication.json" if include_drift else "publication.json"
    run.save(receipt, {"mlflow_run_id": run_id, "publication_key": key, "models": models})
    return run_id
