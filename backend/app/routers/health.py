"""Liveness / readiness endpoint."""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.ml_service import get_service
from backend.app.schemas import HealthOut

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    try:
        svc = get_service()
        loaded = svc.is_loaded
        return HealthOut(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            model_name=svc.model_name if loaded else None,
            trained_at=svc.metadata.get("trained_at") if loaded else None,
        )
    except Exception:
        return HealthOut(status="degraded", model_loaded=False)
