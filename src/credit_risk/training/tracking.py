"""Publish evaluated models as MLflow Tracking artifacts in an exploratory experiment."""

import os
from pathlib import Path
from tempfile import gettempdir
from typing import TYPE_CHECKING

from filelock import FileLock
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from credit_risk.training.artifacts import PipelineError, json_bytes, sha256
from credit_risk.training.pipeline import PipelineRun

if TYPE_CHECKING:
    from credit_risk.training.drift_scenarios import DriftRun

EXPERIMENT = "credit-risk-stage1"
LOCAL_TRACKING = Path(".mlflow")


def publish(run: PipelineRun, tracking_uri: str | None, *, drift: "DriftRun | None" = None) -> str:
    manifest, _ = run.model_bundle()
    evaluation = run.load_evaluation(manifest)
    models = manifest["models"]
    files = [
        "contract.json",
        "profile.json",
        "splits.json",
        "fit/models.json",
        "fit/pipelines.zip",
        "fit/onnx/manifest.json",
        f"fit/onnx/{manifest['onnx']['model_file']}",
        "evaluation.json",
    ]
    metrics = {
        f"{split}.{model}.{metric}": value
        for split, results in evaluation["results"].items()
        for model, report in results.items()
        for metric, value in report["metrics"].items()
    }

    key = sha256(
        json_bytes(
            {
                "execution": run.execution,
                "models": models,
                "onnx_model_version": manifest["onnx"]["model_version"],
                "split_sha256": manifest["split_sha256"],
                "metrics": metrics,
                "drift": False,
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
                    "split_sha256": manifest["split_sha256"],
                    "training_source_sha256": run.lineage["code"]["training_source_sha256"],
                    "git_commit": run.lineage["git_commit"] or "unavailable",
                    "model_fingerprint": models["logistic"],
                    "onnx_model_version": manifest["onnx"]["model_version"],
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

        receipt = {
            "mlflow_run_id": run_id,
            "publication_key": key,
            "models": models,
            "onnx_model": manifest["onnx"],
            "split_sha256": manifest["split_sha256"],
        }
        run.save("publication.json", receipt)
        if drift is not None:
            publish_drift(client, record, drift, receipt)
    return run_id


def publish_drift(client: MlflowClient, record, drift: "DriftRun", baseline_receipt: dict) -> None:
    from credit_risk.training.drift_scenarios import PERIODS, SCENARIOS

    if (
        drift.model != baseline_receipt["models"]["logistic"]
        or drift.lineage["split_sha256"] != baseline_receipt["split_sha256"]
    ):
        raise PipelineError("Drift reports belong to a different baseline run")

    metrics = {}
    files = {}
    for scenario in SCENARIOS:
        scores = drift.load(f"{scenario}/scores.json")
        tests = drift.load(f"{scenario}/tests.json")
        if scores["model"] != drift.model or tests["model"] != drift.model:
            raise PipelineError("Drift outputs refer to a different model artifact")
        artifacts = [f"{scenario}/scores.json", f"{scenario}/tests.json"]
        for period in PERIODS:
            manifest_path = f"{scenario}/manifests/{period}.json"
            manifest = drift.load(manifest_path)
            results = scores["results"][period]
            if manifest["snapshot_sha256"] != results["snapshot_sha256"]:
                raise PipelineError("Drift outputs refer to a different snapshot")
            artifacts.append(manifest_path)
            prefix = f"{scenario}.{period}"
            metrics[f"{prefix}.default_prevalence"] = results["default_prevalence"]
            metrics[f"{prefix}.unemployed_fraction"] = results["unemployed_fraction"]
            metrics.update(
                {
                    f"{prefix}.{name}": value
                    for name, value in results["evaluation"]["metrics"].items()
                }
            )
        files.update({name: sha256((drift.output / name).read_bytes()) for name in artifacts})
        for period in PERIODS[1:]:
            for reference in ("train", "T0"):
                name = f"{scenario}/html/{period}-vs-{reference}.html"
                digest = sha256((drift.output / name).read_bytes())
                if digest != tests["reports_sha256"].get(name):
                    raise PipelineError("Drift HTML fingerprint mismatch")
                files[name] = digest

    artifact_id = sha256(json_bytes(files))
    prefix = f"drift/{artifact_id}"
    completion_tag = f"drift.publication.{artifact_id}"
    run_id = record.info.run_id
    if client.get_run(run_id).data.tags.get(completion_tag) != "complete":
        client.log_batch(
            run_id,
            metrics=[
                Metric(f"drift.{artifact_id[:16]}.{key}", value, record.info.start_time, 0)
                for key, value in metrics.items()
                if value is not None
            ],
        )
        for name in files:
            client.log_artifact(
                run_id,
                str(drift.output / name),
                artifact_path=f"{prefix}/{Path(name).parent.as_posix()}",
            )
        client.set_tag(run_id, completion_tag, "complete")
    drift.save(
        "publication.json",
        {
            **baseline_receipt,
            "artifact_path": prefix,
            "artifacts_sha256": files,
        },
    )
