from pathlib import Path

import pytest

from credit_risk.training.contracts import ContractError, read_source
from credit_risk.training.pipeline import profile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_valid_fixture_passes_pandera_and_reports_consistency() -> None:
    frame = read_source((FIXTURES / "loans_valid.csv").read_bytes())
    report = profile(frame)

    assert report["rows"] == 3
    assert report["columns"] == 22
    assert set(report["null_counts"].values()) == {0}
    assert report["exact_duplicate_rows"] == 0
    assert report["domain_counts"]["loan_paid_back"] == {"0": 1, "1": 2}
    frame.loc[0, "annual_income"] = 0.0
    frame.loc[0, "current_balance"] = 40_000.0
    assert all(value == 1 for value in profile(frame)["consistency_review"].values())


def test_invalid_fixture_reports_each_hard_failure_without_raw_values() -> None:
    with pytest.raises(ContractError) as rejected:
        read_source((FIXTURES / "loans_invalid.csv").read_bytes())

    assert rejected.value.violations == {
        "age.greater_than": 1,
        "annual_income.not_nullable": 1,
        "monthly_income.not_nullable": 1,
        "loan_paid_back.isin": 1,
        "batch.duplicate_rows": 2,
    }


@pytest.mark.parametrize(
    ("original", "changed", "rule"),
    [
        (b",loan_term,", b",age,", "batch.duplicate_columns"),
        (b"age,gender,", b"id,gender,", "age.required_column"),
        (b",loan_term,", b",extra,", "batch.extra_columns"),
        (b",640,", b",640.0,", "credit_score.invalid_type"),
        (b",48000,", b",inf,", "annual_income.finite"),
        (b",Car,", b",Invented,", "loan_purpose.isin"),
    ],
)
def test_contract_rejects_invalid_schema_types_and_domains(original, changed, rule) -> None:
    good = (FIXTURES / "loans_valid.csv").read_bytes()
    content = good.replace(original, changed, 1)
    with pytest.raises(ContractError) as rejected:
        read_source(content)
    assert rejected.value.violations[rule] == 1
