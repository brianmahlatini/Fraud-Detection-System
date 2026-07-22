"""Scoring endpoints: single, batch, and per-transaction SHAP explanation."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.ml_service import MLService, ModelNotLoadedError, get_service
from backend.app.models import ScoredTransaction
from backend.app.schemas import (
    BatchTransactionsIn,
    ExplanationOut,
    ScoreOut,
    TransactionIn,
)

router = APIRouter(prefix="/api/v1", tags=["scoring"])


def _persist(db: Session, txn: TransactionIn, decision: dict) -> None:
    row = ScoredTransaction(
        transaction_id=decision["transaction_id"],
        customer_id=decision["customer_id"],
        amount=txn.amount,
        merchant_category=txn.merchant_category,
        device_type=txn.device_type,
        country=txn.country,
        card_present=txn.card_present,
        risk_score=decision["risk_score"],
        threshold=decision["threshold"],
        is_fraud_prediction=decision["is_fraud_prediction"],
        risk_band=decision["risk_band"],
        model_name=decision["model_name"],
        raw_features=txn.model_dump(mode="json"),
        scored_at=decision["scored_at"],
    )
    db.add(row)


@router.post("/score", response_model=ScoreOut)
def score_transaction(
    txn: TransactionIn,
    db: Session = Depends(get_db),
    svc: MLService = Depends(get_service),
) -> ScoreOut:
    try:
        decision = svc.score(txn.model_dump())
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    _persist(db, txn, decision)
    db.commit()
    return ScoreOut(**decision)


@router.post("/score/batch", response_model=list[ScoreOut])
def score_batch(
    payload: BatchTransactionsIn,
    db: Session = Depends(get_db),
    svc: MLService = Depends(get_service),
) -> list[ScoreOut]:
    try:
        decisions = svc.score_batch([t.model_dump() for t in payload.transactions])
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    for txn, decision in zip(payload.transactions, decisions):
        _persist(db, txn, decision)
    db.commit()
    return [ScoreOut(**d) for d in decisions]


@router.post("/explain", response_model=ExplanationOut)
def explain_transaction(
    txn: TransactionIn,
    svc: MLService = Depends(get_service),
) -> ExplanationOut:
    """On-the-fly SHAP attribution for an arbitrary transaction payload."""
    try:
        result = svc.explain(txn.model_dump())
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if result is None:
        raise HTTPException(status_code=503, detail="Explainer unavailable.")
    return ExplanationOut(**result)
