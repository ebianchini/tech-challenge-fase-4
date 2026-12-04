from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from credit_risk.training.artifacts import PipelineError, write_json
from credit_risk.training.drift_scenarios import load_config, period_plans
from credit_risk.training.drift_statistics import compare, paired_permutation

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
    config["operational_thresholds"]["psi_minimum"] = 0.1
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
