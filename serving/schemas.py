
"""
API SCHEMAS
===========

Defines request and response contracts for the fraud
detection REST API.

Input:
    Exactly 30 numerical transaction features.

Output:
    Fraud probability, classification and model threshold.
"""

from typing import Dict, Literal

import math

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator
)


# ---------------------------------------------------------
# 1. Expected input features
# ---------------------------------------------------------

FEATURE_NAMES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

FEATURE_SET = set(FEATURE_NAMES)


# ---------------------------------------------------------
# 2. Prediction request schema
# ---------------------------------------------------------

class TransactionRequest(BaseModel):
    """
    Request schema for a single transaction.

    Example:
    {
        "features": {
            "Time": 1000.0,
            "V1": 0.1,
            ...
            "Amount": 250.0
        }
    }
    """

    features: Dict[str, float] = Field(
        ...,
        description="Transaction features: Time, V1-V28 and Amount."
    )

    @model_validator(mode="after")
    def validate_feature_names(self):

        supplied_features = set(self.features.keys())

        missing_features = FEATURE_SET - supplied_features
        unexpected_features = supplied_features - FEATURE_SET

        if missing_features:
            raise ValueError(
                f"Missing features: {sorted(missing_features)}"
            )

        if unexpected_features:
            raise ValueError(
                f"Unexpected features: {sorted(unexpected_features)}"
            )

        return self

    @field_validator("features", mode="before")
    @classmethod
    def validate_feature_values(cls, value):

        if not isinstance(value, dict):
            raise ValueError("Features must be a JSON object.")

        for name, number in value.items():

            if isinstance(number, bool):
                raise ValueError(
                    f"Boolean value is not allowed for feature: {name}"
                )

            if not isinstance(number, (int, float)):
                raise ValueError(
                    f"Feature '{name}' must be numeric."
                )

            if not math.isfinite(number):
                raise ValueError(
                    f"Feature '{name}' must be finite."
                )

        return value


# ---------------------------------------------------------
# 3. Prediction response schema
# ---------------------------------------------------------

class PredictionResponse(BaseModel):

    prediction: Literal["FRAUD", "GENUINE"]

    fraud_probability: float = Field(
        ge=0,
        le=1
    )

    decision_threshold: float = Field(
        ge=0,
        le=1
    )

    model_name: str

    status: str


# ---------------------------------------------------------
# 4. Health response schema
# ---------------------------------------------------------

class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    model_name: str
