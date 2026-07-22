"""Model loading + scoring service.

Loaded once at application startup and held in module state. Encapsulates the
fitted pipeline, the tuned threshold, and (lazily) the SHAP explainer so the
routers never touch model internals.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd

from ml.config import BACKGROUND_FILE, METADATA_FILE, MODEL_FILE
from ml.features import engineer_features

logger = logging.getLogger("fraud.ml")


class ModelNotLoadedError(RuntimeError):
    pass


class MLService:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.pipeline = None
        self.metadata: dict = {}
        self._background = None
        self._explainer = None  # built lazily on first explain()

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        model_path = os.path.join(self.model_dir, MODEL_FILE)
        meta_path = os.path.join(self.model_dir, METADATA_FILE)
        if not (os.path.exists(model_path) and os.path.exists(meta_path)):
            logger.warning("No model artifacts found in %s", self.model_dir)
            return False
        self.pipeline = joblib.load(model_path)
        with open(meta_path) as f:
            self.metadata = json.load(f)
        bg_path = os.path.join(self.model_dir, BACKGROUND_FILE)
        if os.path.exists(bg_path):
            self._background = joblib.load(bg_path)
        self._explainer = None
        logger.info(
            "Loaded model '%s' (threshold=%.3f)",
            self.metadata.get("model_name"),
            self.metadata.get("threshold", 0.5),
        )
        return True

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    @property
    def model_name(self) -> str:
        return self.metadata.get("model_name", "unknown")

    def _require(self) -> None:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model artifacts are not loaded.")

    # ---------------------------------------------------------------- scoring
    def _frame(self, txn: dict) -> pd.DataFrame:
        """Build the engineered feature frame for a single transaction dict."""
        cols = self.metadata["feature_columns"]
        raw = engineer_features(pd.DataFrame([txn]))
        return raw[cols]

    @staticmethod
    def _band(proba: float, threshold: float) -> str:
        if proba >= threshold:
            return "HIGH"
        if proba >= threshold / 2:
            return "MEDIUM"
        return "LOW"

    def score(self, txn: dict) -> dict:
        """Score one transaction dict → decision payload."""
        self._require()
        proba = float(self.pipeline.predict_proba(self._frame(txn))[:, 1][0])
        thr = self.threshold
        return {
            "transaction_id": txn.get("transaction_id") or str(uuid.uuid4()),
            "customer_id": str(txn["customer_id"]),
            "risk_score": round(proba, 6),
            "threshold": thr,
            "is_fraud_prediction": int(proba >= thr),
            "risk_band": self._band(proba, thr),
            "model_name": self.model_name,
            "scored_at": datetime.now(timezone.utc),
        }

    def score_batch(self, txns: list[dict]) -> list[dict]:
        self._require()
        cols = self.metadata["feature_columns"]
        frame = engineer_features(pd.DataFrame(txns))[cols]
        probas = self.pipeline.predict_proba(frame)[:, 1]
        thr = self.threshold
        results = []
        for txn, proba in zip(txns, probas):
            proba = float(proba)
            results.append(
                {
                    "transaction_id": txn.get("transaction_id") or str(uuid.uuid4()),
                    "customer_id": str(txn["customer_id"]),
                    "risk_score": round(proba, 6),
                    "threshold": thr,
                    "is_fraud_prediction": int(proba >= thr),
                    "risk_band": self._band(proba, thr),
                    "model_name": self.model_name,
                    "scored_at": datetime.now(timezone.utc),
                }
            )
        return results

    # ------------------------------------------------------------ explainability
    def explain(self, txn: dict, top_k: int = 8) -> Optional[dict]:
        self._require()
        if self._background is None:
            return None
        if self._explainer is None:
            from ml.explain import FraudExplainer

            self._explainer = FraudExplainer(self.pipeline, self._background)
        result = self._explainer.explain(self._frame(txn), top_k=top_k)
        proba = float(self.pipeline.predict_proba(self._frame(txn))[:, 1][0])
        return {
            "transaction_id": txn.get("transaction_id") or str(uuid.uuid4()),
            "risk_score": round(proba, 6),
            **result,
        }


# Module-level singleton wired up in main.py's lifespan.
_service: Optional[MLService] = None


def init_service(model_dir: str) -> MLService:
    global _service
    _service = MLService(model_dir)
    _service.load()
    return _service


def get_service() -> MLService:
    if _service is None:
        raise ModelNotLoadedError("ML service not initialised.")
    return _service
