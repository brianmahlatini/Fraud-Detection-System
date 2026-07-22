"""Pydantic request/response models for the API.

The transaction schema mirrors the canonical raw columns from the data
generator. `hour` and `day_of_week` can be supplied explicitly or derived from
an optional ISO `timestamp`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class TransactionIn(BaseModel):
    transaction_id: Optional[str] = Field(
        default=None, description="Client id; a UUID is generated if omitted."
    )
    customer_id: str = Field(..., examples=["10432"])
    amount: float = Field(..., ge=0, examples=[249.90])
    merchant_category: str = Field(..., examples=["electronics"])
    device_type: str = Field(..., examples=["web"])
    country: str = Field(..., examples=["ZA"])
    card_present: int = Field(..., ge=0, le=1, examples=[0])
    is_foreign: int = Field(..., ge=0, le=1, examples=[0])
    distance_from_home_km: float = Field(..., ge=0, examples=[12.3])
    amount_to_avg_ratio: float = Field(..., ge=0, examples=[1.4])
    txn_count_1h: int = Field(..., ge=0, examples=[1])
    txn_count_24h: int = Field(..., ge=0, examples=[6])
    seconds_since_last_txn: float = Field(..., ge=0, examples=[3600])

    timestamp: Optional[datetime] = Field(
        default=None, description="If given, hour/day_of_week are derived from it."
    )
    hour: Optional[int] = Field(default=None, ge=0, le=23)
    day_of_week: Optional[int] = Field(default=None, ge=0, le=6)

    @model_validator(mode="after")
    def _fill_time_parts(self) -> "TransactionIn":
        ts = self.timestamp or datetime.now(timezone.utc)
        if self.hour is None:
            self.hour = ts.hour
        if self.day_of_week is None:
            self.day_of_week = ts.weekday()
        return self


class BatchTransactionsIn(BaseModel):
    transactions: list[TransactionIn] = Field(..., min_length=1, max_length=1000)


class ScoreOut(BaseModel):
    model_config = {"protected_namespaces": ()}

    transaction_id: str
    customer_id: str
    risk_score: float = Field(..., description="P(fraud) in [0,1].")
    threshold: float
    is_fraud_prediction: int
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    model_name: str
    scored_at: datetime


class ShapContribution(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class ExplanationOut(BaseModel):
    transaction_id: str
    risk_score: float
    base_value: float
    contributions: list[ShapContribution]


class TransactionRecordOut(ScoreOut):
    id: int
    amount: float
    merchant_category: str
    device_type: str
    country: str
    card_present: int


class PagedTransactions(BaseModel):
    total: int
    items: list[TransactionRecordOut]


class StatsOut(BaseModel):
    total_scored: int
    flagged_fraud: int
    fraud_rate: float
    avg_risk_score: float
    band_counts: dict[str, int]
    total_amount_flagged: float
    hourly_volume: list[dict]
    top_merchant_categories: list[dict]


class HealthOut(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    trained_at: Optional[str] = None
