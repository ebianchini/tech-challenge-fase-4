CONTRACT_VERSION = "1.0"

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
