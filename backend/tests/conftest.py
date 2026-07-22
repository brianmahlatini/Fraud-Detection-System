"""Test fixtures: train a small model, point the app at a temp SQLite DB.

Environment is configured *before* importing any backend module so the cached
Settings and the SQLAlchemy engine pick up the test database + model dir.
"""
from __future__ import annotations

import os
import tempfile

import pytest

# Build artifacts + DB in a session-lifetime temp dir.
_TMP = tempfile.mkdtemp(prefix="fraud_test_")
_MODEL_DIR = os.path.join(_TMP, "artifacts")
_DB_PATH = os.path.join(_TMP, "test.db").replace("\\", "/")

os.environ["MODEL_DIR"] = _MODEL_DIR
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_PATH}"
os.environ["CORS_ORIGINS"] = "http://localhost:5173"


@pytest.fixture(scope="session", autouse=True)
def _train_model():
    from data.generate_data import generate
    from ml.train import train

    os.makedirs(_MODEL_DIR, exist_ok=True)
    data_path = os.path.join(_TMP, "txns.csv")
    generate(rows=6000, fraud_rate=0.04, seed=11).to_csv(data_path, index=False)
    train(data_path, _MODEL_DIR, use_smote=False)
    yield


@pytest.fixture(scope="session")
def client(_train_model):
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    app = create_app()
    with TestClient(app) as c:  # triggers lifespan (init_db + init_service)
        yield c


@pytest.fixture
def sample_txn() -> dict:
    return {
        "customer_id": "10432",
        "amount": 249.90,
        "merchant_category": "electronics",
        "device_type": "web",
        "country": "ZA",
        "card_present": 0,
        "is_foreign": 0,
        "distance_from_home_km": 12.3,
        "amount_to_avg_ratio": 1.4,
        "txn_count_1h": 1,
        "txn_count_24h": 6,
        "seconds_since_last_txn": 3600,
        "hour": 14,
        "day_of_week": 2,
    }
