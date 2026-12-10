import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskScore:
    default_probability: float
    repayment_probability: float

    def __post_init__(self) -> None:
        probabilities = (self.default_probability, self.repayment_probability)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
            raise ValueError("Risk probabilities must be finite values in [0, 1]")
