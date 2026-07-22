"""Feature engineering + preprocessing.

Two responsibilities:

1. `engineer_features` — pure, row-wise derivations that work identically on a
   full training DataFrame and on a single transaction at scoring time. No
   fitted state, so train/serve skew is impossible here.
2. `build_preprocessor` — a scikit-learn ColumnTransformer (scaling +
   one-hot) that *is* fitted and shipped inside the model Pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.config import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic engineered columns. Returns a new DataFrame."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"].clip(lower=0))
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 23)).astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    # Velocity: recent transaction pressure relative to a day's baseline.
    out["velocity_ratio"] = out["txn_count_1h"] / (out["txn_count_24h"] + 1.0)
    out["high_value_flag"] = (out["amount_to_avg_ratio"] > 3.0).astype(int)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Column transformer over numeric (scaled) + categorical (one-hot)."""
    numeric = NUMERIC_FEATURES + ENGINEERED_FEATURES
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable names for the transformed feature matrix (for SHAP)."""
    return list(preprocessor.get_feature_names_out())


def wrap_with_preprocessor(estimator) -> Pipeline:
    """Compose preprocessing + estimator into a single fitted-together Pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )
