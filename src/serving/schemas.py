"""Request/response contracts for the scoring API."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model


class TransactionBase(BaseModel):
    # Unknown fields are rejected so a renamed or misspelled feature fails
    # loudly instead of being silently ignored and scored as missing.
    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = Field(None, max_length=64)
    # Accepted for compatibility with the source schema but never used:
    # it is an offset from the dataset start and meaningless on live traffic.
    Time: Optional[float] = None
    # Upper bound is a sanity limit well above the training maximum, so an
    # absurd value is rejected at the door rather than scored.
    Amount: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)


# V1..V28 are anonymised PCA components; all are required, so a payload with
# a missing component gets a 422 rather than a guessed imputation.
_PCA_FIELDS = {f"V{i}": (float, Field(allow_inf_nan=False)) for i in range(1, 29)}
Transaction = create_model("Transaction", __base__=TransactionBase, **_PCA_FIELDS)


class PredictionResponse(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    is_fraud: bool
    threshold: float
    # True when the model could not score and the training fraud rate was
    # returned instead; callers must not treat such a response as a model score.
    fallback_used: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
