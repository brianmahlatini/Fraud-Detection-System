"""ORM models — one row per scored transaction decision."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ScoredTransaction(Base):
    __tablename__ = "scored_transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)

    # Raw transaction attributes (kept for audit + retraining).
    amount: Mapped[float] = mapped_column(Float)
    merchant_category: Mapped[str] = mapped_column(String(48))
    device_type: Mapped[str] = mapped_column(String(24))
    country: Mapped[str] = mapped_column(String(8))
    card_present: Mapped[int] = mapped_column(Integer)

    # Model decision.
    risk_score: Mapped[float] = mapped_column(Float, index=True)
    threshold: Mapped[float] = mapped_column(Float)
    is_fraud_prediction: Mapped[int] = mapped_column(Integer, index=True)
    risk_band: Mapped[str] = mapped_column(String(8), index=True)  # LOW/MEDIUM/HIGH
    model_name: Mapped[str] = mapped_column(String(48))

    # Full raw payload as submitted (JSON), for replay/retraining.
    raw_features: Mapped[dict] = mapped_column(JSON)

    scored_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )

    __table_args__ = (
        Index("ix_scored_band_time", "risk_band", "scored_at"),
    )
