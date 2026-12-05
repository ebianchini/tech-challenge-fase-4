import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from mlflow import MlflowClient

from credit_risk.training import tracking
from credit_risk.training.artifacts import PipelineError, read_json, sha256
from credit_risk.training.baseline import predict_default
from credit_risk.training.cli import main
from credit_risk.training.contracts import FEATURES, TARGET, ContractError
from credit_risk.training.drift import generate_reports, score_scenarios, simulate, snapshot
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
    assert {artifact.path for artifact in client.list_artifacts(record.info.run_id, "fit")} == {
        "fit/models.json",
        "fit/pipelines.zip",
    }
    experiment_id = record.info.experiment_id
    assert tracking.publish(run, None, include_drift=False) == record.info.run_id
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


def test_drift_tasks_use_validated_holdout_and_preserve_scenario_isolation(
    synthetic_loans, tmp_path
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
    for scenario, expected in (("data", [0, 3, 6]), ("concept", [0, 6, 12])):
        simulate(run, scenario)
        periods = run.load(f"drift/{scenario}/scenario.json")["periods"]
        selection = [periods[name]["selected_positions"] for name in ("T0", "T1", "T2")]
        assert list(map(len, selection)) == expected
        assert set(selection[1]) < set(selection[2])
        frame = snapshot(holdout, scenario, periods["T2"])
        if scenario == "concept":
            assert frame[list(FEATURES)].equals(holdout[list(FEATURES)])
            assert (frame[TARGET] != holdout[TARGET]).sum() == 12
        else:
            assert frame[TARGET].equals(holdout[TARGET])
            assert np.allclose(frame.annual_income, holdout.annual_income * 1.05)

    score_scenarios(run)
    generate_reports(run)
    reports = list((output / "drift").rglob("*.html"))
    assert len(reports) == 8
    assert all("Simulacao sintetica" in report.read_text(encoding="utf-8") for report in reports)
    concept_scores = run.load("drift/concept/scores.json")
    assert concept_scores["synthetic_labels"]
    assert (
        concept_scores["results"]["T0"]["score_histogram"]
        == concept_scores["results"]["T2"]["score_histogram"]
    )

    invalid_run = PipelineRun(INVALID, output, Path("params.json"))
    with pytest.raises(PipelineError, match="out of date"):
        simulate(invalid_run, "data")
    with pytest.raises(PipelineError, match="out of date"):
        score_scenarios(invalid_run)
