"""Generate a reproducible integration fixture with no applicant data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic_loans(path: Path, rows: int = 800) -> None:
    seeds = np.random.default_rng(1701)
    position = np.arange(rows)
    monthly_income = 2600 + (position * 17 % 7000)
    score = seeds.integers(380, 810, rows)
    default_risk = 0.10 + 0.26 * (score < 580)

    frame = pd.DataFrame(
        {
            "age": 19 + position % 56,
            "gender": np.take(["Female", "Male", "Other"], position % 3),
            "marital_status": np.take(["Single", "Married", "Widowed"], position % 3),
            "education_level": np.take(["High School", "Other", "PhD"], position % 3),
            "employment_status": seeds.choice(
                ["Employed", "Self-employed", "Unemployed"], rows, p=[0.7, 0.2, 0.1]
            ),
            "annual_income": monthly_income * 12,
            "monthly_income": monthly_income,
            "debt_to_income_ratio": seeds.uniform(0.05, 0.60, rows).round(4),
            "credit_score": score,
            "loan_amount": 4000 + position,
            "loan_purpose": seeds.choice(["Home", "Education", "Car"], rows),
            "loan_term": seeds.choice([36, 60], rows),
            "interest_rate": seeds.uniform(4, 18, rows).round(2),
            "installment": seeds.uniform(250, 500, rows).round(2),
            "grade_subgrade": seeds.choice(["A1", "B2", "C1"], rows),
            "num_of_open_accounts": seeds.integers(0, 10, rows),
            "total_credit_limit": seeds.integers(20_000, 70_000, rows),
            "current_balance": seeds.integers(1000, 19_000, rows),
            "delinquency_history": seeds.integers(0, 2, rows),
            "public_records": seeds.integers(0, 2, rows),
            "num_of_delinquencies": seeds.integers(0, 4, rows),
            "loan_paid_back": (seeds.random(rows) >= default_risk).astype(int),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--rows", type=int, default=800)
    args = parser.parse_args()
    write_synthetic_loans(args.path, args.rows)
