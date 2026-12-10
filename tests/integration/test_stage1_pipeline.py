import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from credit_risk.api.app import create_app
from credit_risk.infrastructure.onnx_model import OnnxRiskModel
from credit_risk.training import tracking
from credit_risk.training.artifacts import PipelineError, read_json, sha256
from credit_risk.training.baseline import predict_default
from credit_risk.training.cli import main
from credit_risk.training.contracts import FEATURES, TARGET, ContractError
from credit_risk.training.drift import generate_reports, score_scenarios
from credit_risk.training.drift_scenarios import DriftRun, simulate, snapshot
from credit_risk.training.pipeline import PipelineRun

INVALID = Path(__file__).resolve().parents[1] / "fixtures" / "loans_invalid.csv"


def test_baseline_and_mlflow_retry_then_invalid_run_preserves_artifacts(
    synthetic_loans,
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    tracking_dir = tmp_path / "tracking"
    monkeypatch.setattr(tracking, "LOCAL_TRACKING", tracking_dir)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    output = tmp_path / "results"
    main(["train", "--source", str(synthetic_loans), "--output", str(output)])
    run = PipelineRun(synthetic_loans, output, Path("params.json"))
    receipt = read_json(output / "publication.json")
    assert run.load("splits.json")["counts"] == {"train": 560, "validation": 120, "test": 120}
    assert run.lineage["source"]["origin"] == "alternate_input"
    assert receipt["models"].keys() == {"logistic", "dummy"}

    partitions = run.partitions()
    models = run.models()
    evaluation = run.load("evaluation.json")
    assert set(evaluation["results"]) == {"validation", "test"}
    assert evaluation["threshold_purpose"] == "offline_diagnostic_only"
    with ZipFile(output / "fit/pipelines.zip") as bundle:
        for digest in receipt["models"].values():
            assert sha256(bundle.read(f"{digest}.pkl")) == digest
    for model in models.values():
        scaler = model.named_steps["preprocess"].named_transformers_["numeric"]
        assert scaler.n_samples_seen_ == len(partitions["train"])
        assert scaler.mean_[0] == pytest.approx(partitions["train"].annual_income.mean())
        test_features = partitions["test"][list(FEATURES)].head(3).copy()
        test_features["loan_purpose"] = "New category"
        probabilities = predict_default(model, test_features)
        assert np.allclose(probabilities, model.predict_proba(test_features)[:, 0])
        with pytest.raises(ContractError):
            predict_default(model, test_features.assign(annual_income=np.inf))

    client = MlflowClient(tracking_uri=f"sqlite:///{(tracking_dir / 'tracking.db').as_posix()}")
    record = client.get_run(receipt["mlflow_run_id"])
    assert record.info.status == "FINISHED"
    assert (
        record.data.metrics["test.logistic.pr_auc"]
        == evaluation["results"]["test"]["logistic"]["metrics"]["pr_auc"]
    )
    assert record.data.tags["model_registry_status"] == "exploratory_only_gates_pending"
    assert record.data.tags["onnx_model_version"] == receipt["onnx_model"]["model_version"]
    assert record.data.tags["split_sha256"] == receipt["split_sha256"]
    assert evaluation["split_sha256"] == receipt["split_sha256"]
    assert {artifact.path for artifact in client.list_artifacts(record.info.run_id, "fit")} == {
        "fit/models.json",
        "fit/pipelines.zip",
        "fit/onnx",
    }
    experiment_id = record.info.experiment_id
    assert tracking.publish(run, None) == record.info.run_id
    assert len(client.search_runs([experiment_id])) == 1

    existing = {path: sha256(path.read_bytes()) for path in output.rglob("*") if path.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("A downstream operation was called after a contract failure")

    for command in ("profile_data", "split", "fit", "evaluate"):
        monkeypatch.setattr(PipelineRun, command, forbidden)
    monkeypatch.setattr(tracking, "publish", forbidden)
    capsys.readouterr()
    with pytest.raises(SystemExit) as blocked:
        main(["train", "--source", str(INVALID), "--output", str(output)])
    assert blocked.value.code == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "INVALID_DATA_CONTRACT"
    assert error["violations"]["batch.duplicate_rows"] == 2
    assert {
        path: sha256(path.read_bytes()) for path in output.rglob("*") if path.is_file()
    } == existing
    assert len(client.search_runs([experiment_id])) == 1


def test_baseline_bundle_and_evaluation_require_the_original_split(
    synthetic_loans, tmp_path, monkeypatch
):
    run = PipelineRun(synthetic_loans, tmp_path / "results", Path("params.json"))
    run.validate()
    run.profile_data()
    run.split()
    run.fit()
    run.evaluate()

    saved_split = run.load("splits.json")
    positions = saved_split["positions"]
    positions["validation"], positions["test"] = positions["test"], positions["validation"]
    run.save("splits.json", saved_split)
    with pytest.raises(PipelineError, match="Model bundle belongs to a different split"):
        run.evaluate()

    # Refitting the same training rows yields the same model, but the evaluation is stale.
    run.fit()
    manifest, _ = run.model_bundle()
    onnx_manifest = read_json(run.output / "fit/onnx/manifest.json")
    onnx_model = OnnxRiskModel.load(
        run.output / "fit/onnx" / onnx_manifest["model_file"],
        run.output / "fit/onnx/manifest.json",
    )
    validation_features = run.partitions()["validation"][list(FEATURES)]
    expected_probabilities = run.models()["logistic"].predict_proba(validation_features)[:, 0]
    actual_probabilities, actual_classes = onnx_model.predict(
        validation_features.to_dict(orient="records")
    )
    assert np.allclose(expected_probabilities, actual_probabilities, rtol=0, atol=1e-5)
    assert np.array_equal(
        run.models()["logistic"].predict(validation_features),
        actual_classes,
    )
    assert onnx_manifest["equivalence"]["includes_unseen_categories"] is True
    monkeypatch.setenv(
        "CREDIT_RISK_MODEL_PATH",
        str(run.output / "fit/onnx" / onnx_manifest["model_file"]),
    )
    monkeypatch.setenv(
        "CREDIT_RISK_MODEL_MANIFEST_PATH",
        str(run.output / "fit/onnx/manifest.json"),
    )
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        api_response = client.post(
            "/v1/credit-risk/score",
            json={
                "contract_version": "1.0",
                "applications": [
                    {
                        "features": json.loads(
                            validation_features.head(1).to_json(orient="records")
                        )[0]
                    }
                ],
            },
        )
    assert api_response.status_code == 200
    assert api_response.json()["model_version"] == onnx_model.model_version
    assert manifest["models"] == run.load("evaluation.json")["models"]
    with pytest.raises(PipelineError, match="Evaluation belongs to a different split"):
        tracking.publish(run, None)


def test_drift_tasks_use_validated_holdout_and_preserve_scenario_isolation(
    synthetic_loans, tmp_path, monkeypatch
) -> None:
    output = tmp_path / "results"
    run = PipelineRun(synthetic_loans, output, Path("params.json"))
    with pytest.raises(PipelineError, match="contract.json"):
        run.split()
    run.validate()
    run.profile_data()
    run.split()
    first_split = run.load("splits.json")["positions"]
    run.split()
    assert first_split == run.load("splits.json")["positions"]
    assert len(set().union(*map(set, first_split.values()))) == 800

    run.fit()
    run.evaluate()
    holdout = run.partitions()["test"]
    drift = DriftRun(run, output / "drift", Path("drift.json"))
    for scenario, expected in (("data", [0, 3, 6]), ("concept", [0, 6, 12])):
        simulate(drift, scenario)
        periods = {
            name: drift.load(f"{scenario}/manifests/{name}.json") for name in ("T0", "T1", "T2")
        }
        selection = [periods[name]["transformation"]["selected_positions"] for name in periods]
        assert list(map(len, selection)) == expected
        assert set(selection[1]) < set(selection[2])
        assert periods["T0"]["snapshot_sha256"] == periods["T2"]["holdout_sha256"]
        frame = snapshot(holdout, scenario, periods["T2"]["transformation"])
        if scenario == "concept":
            assert frame.drop(columns=TARGET).equals(holdout.drop(columns=TARGET))
            assert (frame[TARGET] != holdout[TARGET]).sum() == 12
            assert periods["T0"]["features_sha256"] == periods["T2"]["features_sha256"]
            assert periods["T2"]["label_origin"] == "synthetic_unobserved"
        else:
            assert frame[TARGET].equals(holdout[TARGET])
            assert np.allclose(frame.annual_income, holdout.annual_income * 1.05)
            assert np.allclose(frame.monthly_income, holdout.monthly_income * 1.05)
            assert holdout.loc[selection[2], "employment_status"].eq("Employed").all()
            assert (
                frame.employment_status.eq("Unemployed").sum()
                - holdout.employment_status.eq("Unemployed").sum()
                == 6
            )
        simulate(drift, scenario)
        assert periods["T2"] == drift.load(f"{scenario}/manifests/T2.json")

    score_scenarios(drift)
    generate_reports(drift)
    reports = list((output / "drift").rglob("*.html"))
    assert len(reports) == 8
    assert all("Tendência T0–T1–T2" in report.read_text(encoding="utf-8") for report in reports)
    concept_scores = drift.load("concept/scores.json")
    report = (drift.output / "concept/html/T2-vs-T0.html").read_text(encoding="utf-8")
    assert "synthetic_unobserved" in report and "default_recall" in report
    assert "Tendência das estatísticas por coluna" in report
    assert (
        concept_scores["results"]["T0"]["score_histogram"]
        == concept_scores["results"]["T2"]["score_histogram"]
    )

    data_tests = drift.load("data/tests.json")["comparisons"]["T2"]
    assert data_tests["T0"]["sample_design"] == "paired_holdout"
    assert data_tests["T0"]["tests"]["annual_income"]["method"] == "paired_permutation_ks"
    assert data_tests["train"]["sample_design"] == "disjoint_partitions"
    tracking_dir = tmp_path / "tracking"
    monkeypatch.setattr(tracking, "LOCAL_TRACKING", tracking_dir)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mlflow_run = tracking.publish(run, None)
    assert tracking.publish(run, None, drift=drift) == mlflow_run
    published = drift.load("publication.json")
    assert len(published["artifacts_sha256"]) == 18
    assert tracking.publish(run, None, drift=drift) == mlflow_run
    assert published == drift.load("publication.json")

    invalid_run = PipelineRun(INVALID, output, Path("params.json"))
    with pytest.raises(PipelineError, match="out of date"):
        DriftRun(invalid_run, drift.output, Path("drift.json"))
