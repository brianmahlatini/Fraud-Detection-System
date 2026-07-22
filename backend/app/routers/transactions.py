"""Transaction history + per-record SHAP explanation lookups."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.ml_service import MLService, get_service
from backend.app.models import ScoredTransaction
from backend.app.schemas import (
    ExplanationOut,
    PagedTransactions,
    TransactionRecordOut,
)

router = APIRouter(prefix="/api/v1", tags=["transactions"])


@router.get("/transactions", response_model=PagedTransactions)
def list_transactions(
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    risk_band: Optional[str] = Query(None, pattern="^(LOW|MEDIUM|HIGH)$"),
    only_flagged: bool = Query(False),
) -> PagedTransactions:
    stmt = select(ScoredTransaction)
    count_stmt = select(func.count()).select_from(ScoredTransaction)
    if risk_band:
        stmt = stmt.where(ScoredTransaction.risk_band == risk_band)
        count_stmt = count_stmt.where(ScoredTransaction.risk_band == risk_band)
    if only_flagged:
        stmt = stmt.where(ScoredTransaction.is_fraud_prediction == 1)
        count_stmt = count_stmt.where(ScoredTransaction.is_fraud_prediction == 1)

    total = db.execute(count_stmt).scalar_one()
    rows = (
        db.execute(
            stmt.order_by(ScoredTransaction.scored_at.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    items = [
        TransactionRecordOut(
            id=r.id,
            transaction_id=r.transaction_id,
            customer_id=r.customer_id,
            amount=r.amount,
            merchant_category=r.merchant_category,
            device_type=r.device_type,
            country=r.country,
            card_present=r.card_present,
            risk_score=r.risk_score,
            threshold=r.threshold,
            is_fraud_prediction=r.is_fraud_prediction,
            risk_band=r.risk_band,
            model_name=r.model_name,
            scored_at=r.scored_at,
        )
        for r in rows
    ]
    return PagedTransactions(total=total, items=items)


@router.get("/explain/{transaction_id}", response_model=ExplanationOut)
def explain_stored_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
    svc: MLService = Depends(get_service),
) -> ExplanationOut:
    """Recompute SHAP attribution for a previously stored decision."""
    row = db.execute(
        select(ScoredTransaction)
        .where(ScoredTransaction.transaction_id == transaction_id)
        .order_by(ScoredTransaction.scored_at.desc())
    ).scalars().first()
    if row is None:
        raise HTTPException(status_code=404, detail="Transaction not found.")
    result = svc.explain(row.raw_features)
    if result is None:
        raise HTTPException(status_code=503, detail="Explainer unavailable.")
    # Preserve the stored id (raw_features may not carry one).
    result["transaction_id"] = row.transaction_id
    return ExplanationOut(**result)
