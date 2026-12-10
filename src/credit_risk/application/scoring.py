from collections.abc import Mapping, Sequence
from typing import Protocol

from credit_risk.domain.risk_score import RiskScore


class ModelUnavailableError(RuntimeError):
    pass


class InferenceFailure(RuntimeError):
    pass


class ScoringModel(Protocol):
    model_version: str

    def predict_default(self, applications: Sequence[Mapping[str, object]]) -> Sequence[float]: ...


def score_applications(
    model: ScoringModel | None,
    applications: Sequence[Mapping[str, object]],
) -> list[RiskScore]:
    if model is None:
        raise ModelUnavailableError
    if not applications:
        raise InferenceFailure
    probabilities = model.predict_default(applications)
    if len(probabilities) != len(applications):
        raise InferenceFailure
    try:
        return [
            RiskScore(
                default_probability=float(probability),
                repayment_probability=1.0 - float(probability),
            )
            for probability in probabilities
        ]
    except (TypeError, ValueError, OverflowError):
        raise InferenceFailure from None
