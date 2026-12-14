from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from evidently import DataDefinition, Dataset
from scipy.stats import ks_2samp

from credit_risk.training.artifacts import PipelineError, write_json
from credit_risk.training.contracts import NUMERIC_FEATURES
from credit_risk.training.drift import render_evidently_report
from credit_risk.training.drift_scenarios import (
    frame_hash,
    load_config,
    period_plans,
    snapshot,
    snapshot_metadata,
    verified_snapshots,
)
from credit_risk.training.drift_statistics import compare, numeric_test, paired_permutation

CONFIG = Path("drift.json")


@pytest.mark.parametrize(("scenario", "size"), [("data", 100), ("concept", 105)])
def test_rejects_fractional_row_counts(scenario, size) -> None:
    holdout = pd.DataFrame({"employment_status": ["Employed"] * size, "loan_paid_back": [1] * size})
    with pytest.raises(PipelineError, match="cannot represent"):
        period_plans(holdout, scenario, load_config(CONFIG))


@pytest.mark.parametrize("scenario", ["data", "concept"])
def test_fails_when_insufficient_eligible_rows(scenario) -> None:
    holdout = pd.DataFrame({"employment_status": ["Student"] * 120, "loan_paid_back": [0] * 120})
    with pytest.raises(PipelineError, match="requires .* eligible rows"):
        period_plans(holdout, scenario, load_config(CONFIG))


def test_selection_depends_on_seed_and_is_nested() -> None:
    holdout = pd.DataFrame({"employment_status": ["Employed"] * 120})
    config = load_config(CONFIG)
    plans = period_plans(holdout, "data", config)
    assert plans == period_plans(holdout, "data", config)
    assert plans != period_plans(holdout, "data", dict(config, seed=config["seed"] + 1))
    assert set(plans["T1"]["selected_positions"]) < set(plans["T2"]["selected_positions"])


def test_operational_thresholds_require_review(tmp_path) -> None:
    config = load_config(CONFIG)
    updated = tmp_path / "drift.json"
    config["operational_thresholds"].update(
        {
            "review_reference": None,
            "psi_minimum": 0.1,
            "adjusted_p_maximum": None,
            "pr_auc_drop_minimum": None,
        }
    )
    write_json(updated, config)
    with pytest.raises(PipelineError, match="review reference"):
        load_config(updated)


def test_paired_ks_matches_empirical_statistic_and_holm_adjusts_signals() -> None:
    config = load_config(CONFIG)
    old = np.arange(40)
    new = old + 20
    test = paired_permutation(old, new, config, ordered=True)
    assert test == paired_permutation(old, new, config, ordered=True)
    assert test["statistic"] == pytest.approx(ks_2samp(old, new).statistic)
    ref = pd.DataFrame({"annual_income": old, "loan_purpose": ["car"] * 40})
    current = pd.DataFrame({"annual_income": new, "loan_purpose": ["car"] * 40})
    result = compare(ref, current, ["loan_purpose"], config, paired=True)
    income = result["tests"]["annual_income"]
    assert income["holm_p_value"] == pytest.approx(min(1, 2 * income["p_value"]))
    assert result["tests"]["loan_purpose"]["holm_p_value"] == 1
    assert sum(income["reference_counts"]) == sum(income["current_counts"]) == 40
    with pytest.raises(PipelineError, match="same positions"):
        compare(ref, current.iloc[::-1], ["loan_purpose"], config, paired=True)


def test_constant_psi_reference_detects_shifts_both_ways() -> None:
    old = np.full(40, 10.0)
    new = np.repeat([9.0, 10.0, 11.0], [10, 20, 10])
    test = numeric_test(old, new, load_config(CONFIG), paired=True)

    assert test["psi_reference_edges"] == [10.0]
    assert test["reference_counts"] == [0, 40, 0]
    assert test["current_counts"] == [10, 20, 10]
    assert test["psi"] > 0
    assert numeric_test(old, old, load_config(CONFIG), paired=True)["psi"] == 0


def test_concept_manifest_cannot_present_synthetic_labels_as_source() -> None:
    holdout = pd.DataFrame({"loan_paid_back": [1] * 120})
    config = load_config(CONFIG)
    manifests = {}
    for period, plan in period_plans(holdout, "concept", config).items():
        frame = snapshot(holdout, "concept", plan)
        manifests[f"concept/manifests/{period}.json"] = {
            **snapshot_metadata(frame, "concept", period),
            "holdout_sha256": frame_hash(holdout),
            "transformation": plan,
        }
    manifests["concept/manifests/T1.json"]["label_origin"] = "source_holdout"
    run = SimpleNamespace(config=config, load=manifests.__getitem__)

    with pytest.raises(PipelineError, match="concept/T1"):
        list(verified_snapshots(run, holdout, "concept"))


def test_evidently_html_is_reproducible_with_single_category() -> None:
    categories = ["employment_status"]
    schema = DataDefinition(
        numerical_columns=list(NUMERIC_FEATURES), categorical_columns=categories
    )
    reference = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in NUMERIC_FEATURES})
    reference["employment_status"] = "Employed"
    current = reference.assign(annual_income=[1.1, 2.2, 3.3])
    reference = Dataset.from_pandas(reference, data_definition=schema)
    current = Dataset.from_pandas(current, data_definition=schema)

    report = render_evidently_report(current, reference, categories)

    assert report == render_evidently_report(current, reference, categories)
    assert 'id="root_evidently_' in report
    assert "annual_income" in report and "employment_status" in report
