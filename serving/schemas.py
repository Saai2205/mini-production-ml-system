"""Request and response schemas."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


_fields = {"Time": (float, Field(..., ge=0, description="Seconds since first transaction"))}
_fields.update({f"V{i}": (float, Field(...)) for i in range(1, 29)})
_fields["Amount"] = (float, Field(..., ge=0, description="Transaction amount"))

Transaction = create_model("Transaction", __base__=_Strict, **_fields)


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    fraud_probability: Optional[float]
    is_fraud: Optional[bool]
    decision: Literal["approve", "block", "review"]
    degraded: bool
    model_version: Optional[str]


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str]
