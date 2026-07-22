"""Central ML configuration — feature schema, artifact names, and knobs.

Kept deliberately dependency-free so the backend can import it to learn the
feature contract without pulling in training-only libraries.
"""
from __future__ import annotations

# Raw columns emitted by the data generator and accepted by the API.
NUMERIC_FEATURES = [
    "amount",
    "card_present",
    "is_foreign",
    "distance_from_home_km",
    "amount_to_avg_ratio",
    "hour",
    "day_of_week",
    "txn_count_1h",
    "txn_count_24h",
    "seconds_since_last_txn",
]
CATEGORICAL_FEATURES = [
    "merchant_category",
    "device_type",
    "country",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_fraud"

# Derived (engineered) numeric features added by ml/features.py.
ENGINEERED_FEATURES = [
    "log_amount",
    "is_night",
    "is_weekend",
    "velocity_ratio",
    "high_value_flag",
]

# Artifact filenames written to MODEL_DIR.
MODEL_FILE = "model.joblib"          # fitted sklearn Pipeline (preprocess + estimator)
METADATA_FILE = "metadata.json"      # threshold, metrics, model name, feature list
BACKGROUND_FILE = "shap_background.joblib"  # sampled rows for the SHAP explainer

# Objective: recall-weighted F-beta for threshold selection.
FBETA = 2.0

RANDOM_STATE = 42
