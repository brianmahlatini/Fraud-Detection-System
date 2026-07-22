"""SHAP explainability for individual predictions.

Every risk score must be auditable in a banking context. `FraudExplainer`
wraps a fitted pipeline and returns the top signed feature contributions for a
single transaction, mapped back to readable (post-transform) feature names.

It selects the fastest correct explainer for the estimator family:
TreeExplainer for RF/XGB/LGBM, LinearExplainer for logistic regression, and a
KernelExplainer fallback otherwise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features import get_feature_names


class FraudExplainer:
    def __init__(self, pipeline, background: pd.DataFrame):
        import shap

        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocess"]
        self.model = pipeline.named_steps["model"]
        self.feature_names = get_feature_names(self.preprocessor)

        bg_t = self.preprocessor.transform(background)
        model_type = type(self.model).__name__.lower()

        if any(k in model_type for k in ("forest", "xgb", "lgbm", "boost", "tree")):
            self.explainer = shap.TreeExplainer(self.model)
            self._kind = "tree"
        elif "logistic" in model_type or "linear" in model_type:
            self.explainer = shap.LinearExplainer(self.model, bg_t)
            self._kind = "linear"
        else:  # pragma: no cover - defensive fallback
            self.explainer = shap.KernelExplainer(
                lambda x: self.model.predict_proba(x)[:, 1],
                shap.sample(bg_t, 100),
            )
            self._kind = "kernel"

    def explain(self, X_row: pd.DataFrame, top_k: int = 8) -> dict:
        """Return base value + top_k signed contributions for one row."""
        xt = self.preprocessor.transform(X_row)
        values = self.explainer.shap_values(xt)
        # Normalise shape across explainer/version quirks to a 1-D vector for
        # the positive (fraud) class.
        arr = np.asarray(values)
        if arr.ndim == 3:            # (classes, samples, features)
            arr = arr[-1]
        if isinstance(values, list):  # some versions return [neg, pos]
            arr = np.asarray(values[-1])
        row = arr[0] if arr.ndim == 2 else arr

        base = self.explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.ravel(base)[-1])
        else:
            base = float(base)

        order = np.argsort(np.abs(row))[::-1][:top_k]
        contributions = [
            {
                "feature": self.feature_names[i],
                "shap_value": round(float(row[i]), 5),
                "direction": "increases_risk" if row[i] > 0 else "decreases_risk",
            }
            for i in order
        ]
        return {"base_value": round(base, 5), "contributions": contributions}
