"""Versioned contracts for the source CSV and the baseline's scoring features."""

import csv
import io
import re

import numpy as np
import pandas as pd
import pandera.pandas as pa

CONTRACT_VERSION = "1.0"
TARGET = "loan_paid_back"
INTEGER = pd.Int64Dtype()
CATEGORY = pd.StringDtype()

CATEGORY_DOMAINS = {
    "gender": ("Female", "Male", "Other"),
    "marital_status": ("Divorced", "Married", "Single", "Widowed"),
    "education_level": ("Bachelor's", "High School", "Master's", "Other", "PhD"),
    "employment_status": ("Employed", "Retired", "Self-employed", "Student", "Unemployed"),
    "loan_purpose": (
        "Business",
        "Car",
        "Debt consolidation",
        "Education",
        "Home",
        "Medical",
        "Other",
        "Vacation",
    ),
    "grade_subgrade": tuple(f"{grade}{level}" for grade in "ABCDEF" for level in range(1, 6)),
}

NUMERIC_FEATURES = (
    "annual_income",
    "monthly_income",
    "debt_to_income_ratio",
    "credit_score",
    "loan_amount",
    "loan_term",
    "num_of_open_accounts",
    "total_credit_limit",
    "delinquency_history",
    "public_records",
    "num_of_delinquencies",
)
CATEGORICAL_FEATURES = ("employment_status", "loan_purpose")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def finite(*checks: pa.Check) -> pa.Column:
    return pa.Column(float, [pa.Check(np.isfinite, name="finite"), *checks])


COLUMNS = {
    "age": pa.Column(INTEGER, pa.Check.gt(18)),
    "gender": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["gender"])),
    "marital_status": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["marital_status"])),
    "education_level": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["education_level"])),
    "employment_status": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["employment_status"])),
    "annual_income": finite(),
    "monthly_income": finite(),
    "debt_to_income_ratio": finite(pa.Check.ge(0)),
    "credit_score": pa.Column(INTEGER, pa.Check.ge(0)),
    "loan_amount": finite(pa.Check.gt(0)),
    "loan_purpose": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["loan_purpose"])),
    "loan_term": pa.Column(INTEGER, pa.Check.gt(0)),
    "interest_rate": finite(pa.Check.ge(0)),
    "installment": finite(pa.Check.gt(0)),
    "grade_subgrade": pa.Column(CATEGORY, pa.Check.isin(CATEGORY_DOMAINS["grade_subgrade"])),
    "num_of_open_accounts": pa.Column(INTEGER, pa.Check.ge(0)),
    "total_credit_limit": finite(pa.Check.ge(0)),
    "current_balance": finite(),
    "delinquency_history": pa.Column(INTEGER, pa.Check.ge(0)),
    "public_records": pa.Column(INTEGER, pa.Check.ge(0)),
    "num_of_delinquencies": pa.Column(INTEGER, pa.Check.ge(0)),
    TARGET: pa.Column(INTEGER, pa.Check.isin([0, 1])),
}

NONEMPTY = pa.Check(lambda frame: not frame.empty, name="nonempty_batch")
SOURCE_SCHEMA = pa.DataFrameSchema(
    COLUMNS,
    checks=[
        NONEMPTY,
        pa.Check(
            lambda frame: ~frame.duplicated(keep=False), name="duplicate_rows", ignore_na=False
        ),
    ],
    strict=True,
    unique_column_names=True,
)
FEATURE_SCHEMA = pa.DataFrameSchema(
    {
        **{name: COLUMNS[name] for name in NUMERIC_FEATURES},
        **{
            name: pa.Column(CATEGORY, pa.Check.str_matches(r"^\s*\S.*$"))
            for name in CATEGORICAL_FEATURES
        },
    },
    strict=True,
    checks=NONEMPTY,
    unique_column_names=True,
)


class ContractError(ValueError):
    def __init__(self, violations: dict[str, int], rows: int | None = None):
        self.violations = violations
        self.rows = rows
        super().__init__("Data contract rejected the batch")


def _validate(frame: pd.DataFrame, schema: pa.DataFrameSchema) -> pd.DataFrame:
    try:
        return schema.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as error:
        violations = {}
        failures = error.failure_cases
        duplicate_rows = failures["check"].eq("duplicate_rows")
        if duplicate_rows.any():
            violations["batch.duplicate_rows"] = failures.loc[duplicate_rows, "index"].nunique()
        for (column, rule), cases in failures.loc[~duplicate_rows].groupby(
            ["column", "check"], dropna=False
        ):
            # Strict schemas can report an arbitrary extra column name. Only expose known names.
            field = column if column in COLUMNS else "batch"
            key = f"{field}.{rule.split('(')[0]}"
            violations[key] = violations.get(key, 0) + len(cases)
        raise ContractError(violations, len(frame)) from None


def read_source(content: bytes) -> pd.DataFrame:
    """Read exact CSV records and validate their typed representation without repairing data."""
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        violations = {}
        if len(header) != len(set(header)):
            violations["batch.duplicate_columns"] = len(header) - len(set(header))
        if extras := set(header) - COLUMNS.keys():
            violations["batch.extra_columns"] = len(extras)
        for missing in COLUMNS.keys() - set(header):
            violations[f"{missing}.required_column"] = 1
        records = list(reader)
        if violations:
            raise ContractError(violations, len(records))
    except (UnicodeError, csv.Error):
        raise ContractError({"batch.invalid_csv": 1}) from None

    if malformed := sum(len(record) != len(header) for record in records):
        raise ContractError({"batch.invalid_record_width": malformed}, len(records))

    series = {}
    for column, values in zip(
        header, zip(*records, strict=True) if records else [()] * len(header), strict=True
    ):
        dtype = COLUMNS[column].dtype.type
        typed_values = []
        for value in values:
            if not value.strip():
                typed_values.append(None)
                continue
            try:
                if dtype == INTEGER:
                    if not re.fullmatch(r"[+-]?[0-9]+", value):
                        raise ValueError
                    value = int(value)
                    if not -(2**63) <= value < 2**63:
                        raise ValueError
                elif column not in CATEGORY_DOMAINS:
                    value = float(value)
            except ValueError:
                key = f"{column}.invalid_type"
                violations[key] = violations.get(key, 0) + 1
                typed_values.append(None)
            else:
                typed_values.append(value)
        series[column] = pd.Series(typed_values, dtype=dtype)
    if violations:
        raise ContractError(violations, len(records))
    return validate_source(pd.DataFrame(series))


def validate_source(frame: pd.DataFrame) -> pd.DataFrame:
    return _validate(frame, SOURCE_SCHEMA)


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    return _validate(frame, FEATURE_SCHEMA).loc[:, list(FEATURES)]


def schema_manifest() -> dict:
    return {
        "version": CONTRACT_VERSION,
        "source_columns": {
            name: {
                "type": str(column.dtype),
                "nullable": column.nullable,
                "checks": [str(check.error or check.name) for check in column.checks],
            }
            for name, column in COLUMNS.items()
        },
        "exact_duplicate_rows_allowed": False,
        "scoring_features": list(FEATURES),
        "scoring_unseen_categories": "one_hot_ignore_nonempty",
        "target": {"column": TARGET, "default": 0, "repaid": 1},
    }
