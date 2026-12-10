from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

from credit_risk.domain.features import CONTRACT_VERSION


def validate_contract_version(value: str) -> str:
    if value != CONTRACT_VERSION:
        raise ValueError("Unsupported contract version")
    return value


ContractVersion = Annotated[StrictStr, AfterValidator(validate_contract_version)]
NonEmptyCategory = Annotated[StrictStr, Field(min_length=1)]
FiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]


class FeaturePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    annual_income: FiniteFloat
    monthly_income: FiniteFloat
    debt_to_income_ratio: Annotated[FiniteFloat, Field(ge=0)]
    credit_score: Annotated[StrictInt, Field(ge=0)]
    loan_amount: Annotated[FiniteFloat, Field(gt=0)]
    loan_term: Annotated[StrictInt, Field(gt=0)]
    num_of_open_accounts: Annotated[StrictInt, Field(ge=0)]
    total_credit_limit: Annotated[FiniteFloat, Field(ge=0)]
    delinquency_history: Annotated[StrictInt, Field(ge=0)]
    public_records: Annotated[StrictInt, Field(ge=0)]
    num_of_delinquencies: Annotated[StrictInt, Field(ge=0)]
    employment_status: NonEmptyCategory
    loan_purpose: NonEmptyCategory

    @field_validator("employment_status", "loan_purpose")
    @classmethod
    def reject_blank_categories(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Category must not be blank")
        return value


class ApplicationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    features: FeaturePayload


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    contract_version: ContractVersion
    request_id: Annotated[StrictStr, Field(min_length=1, max_length=128)] | None = None
    applications: Annotated[list[ApplicationPayload], Field(min_length=1, max_length=32)]


class ScoreResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prediction_id: str
    default_probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    repayment_probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    contract_version: ContractVersion
    request_id: str
    model_version: str
    results: list[ScoreResult]
