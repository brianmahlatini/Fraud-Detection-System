"""FastAPI application factory + lifespan wiring."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.database import init_db
from backend.app.ml_service import init_service
from backend.app.routers import health, score, stats, transactions

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger("fraud")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting fraud detection API")
    init_db()
    svc = init_service(settings.model_dir)
    if not svc.is_loaded:
        logger.warning(
            "Model not loaded from %s — scoring endpoints will return 503 until "
            "an artifact is present. Run `python -m ml.train`.",
            settings.model_dir,
        )
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Fraud Detection API",
        version="1.0.0",
        description="Real-time credit-card fraud scoring with SHAP explainability.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(score.router)
    app.include_router(transactions.router)
    app.include_router(stats.router)

    @app.get("/", tags=["health"])
    def root() -> dict:
        return {"service": "fraud-detection", "docs": "/docs", "health": "/health"}

    return app


app = create_app()
