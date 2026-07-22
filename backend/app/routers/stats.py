"""Aggregate metrics powering the monitoring dashboard.

Totals and group-bys are computed DB-side (portable across SQLite/Postgres);
the hourly time series is bucketed in Python to avoid dialect-specific date
functions.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import ScoredTransaction
from backend.app.schemas import StatsOut

router = APIRouter(prefix="/api/v1", tags=["stats"])


@router.get("/stats", response_model=StatsOut)
def stats(db: Session = Depends(get_db)) -> StatsOut:
    total = db.execute(
        select(func.count()).select_from(ScoredTransaction)
    ).scalar_one()

    if total == 0:
        return StatsOut(
            total_scored=0,
            flagged_fraud=0,
            fraud_rate=0.0,
            avg_risk_score=0.0,
            band_counts={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            total_amount_flagged=0.0,
            hourly_volume=[],
            top_merchant_categories=[],
        )

    flagged = db.execute(
        select(func.count())
        .select_from(ScoredTransaction)
        .where(ScoredTransaction.is_fraud_prediction == 1)
    ).scalar_one()

    avg_score = db.execute(
        select(func.avg(ScoredTransaction.risk_score))
    ).scalar_one() or 0.0

    amount_flagged = db.execute(
        select(func.coalesce(func.sum(ScoredTransaction.amount), 0.0)).where(
            ScoredTransaction.is_fraud_prediction == 1
        )
    ).scalar_one()

    band_rows = db.execute(
        select(ScoredTransaction.risk_band, func.count()).group_by(
            ScoredTransaction.risk_band
        )
    ).all()
    band_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    band_counts.update({band: int(count) for band, count in band_rows})

    cat_rows = db.execute(
        select(ScoredTransaction.merchant_category, func.count())
        .where(ScoredTransaction.is_fraud_prediction == 1)
        .group_by(ScoredTransaction.merchant_category)
    ).all()
    top_categories = sorted(
        ({"category": c, "count": int(n)} for c, n in cat_rows),
        key=lambda d: d["count"],
        reverse=True,
    )[:6]

    # Hourly volume over the most recent 2000 decisions, bucketed in Python.
    recent = db.execute(
        select(
            ScoredTransaction.scored_at, ScoredTransaction.is_fraud_prediction
        )
        .order_by(ScoredTransaction.scored_at.desc())
        .limit(2000)
    ).all()
    volume: dict[str, Counter] = defaultdict(Counter)
    for scored_at, is_fraud in recent:
        key = scored_at.strftime("%Y-%m-%d %H:00")
        volume[key]["total"] += 1
        volume[key]["fraud"] += int(is_fraud)
    hourly = [
        {"hour": k, "total": v["total"], "fraud": v["fraud"]}
        for k, v in sorted(volume.items())
    ]

    return StatsOut(
        total_scored=int(total),
        flagged_fraud=int(flagged),
        fraud_rate=round(flagged / total, 6),
        avg_risk_score=round(float(avg_score), 6),
        band_counts=band_counts,
        total_amount_flagged=round(float(amount_flagged), 2),
        hourly_volume=hourly,
        top_merchant_categories=top_categories,
    )
