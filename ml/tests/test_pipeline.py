"""End-to-end ML pipeline tests on a small generated dataset."""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate
from ml.config import BACKGROUND_FILE, METADATA_FILE, MODEL_FILE
from ml.evaluate import evaluate, tune_threshold
from ml.features import engineer_features
from ml.train import train


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    df = generate(rows=8000, fraud_rate=0.03, seed=7)
    path = d / "txns.csv"
    df.to_csv(path, index=False)
    return str(path), d


def test_generator_schema_and_balance():
    df = generate(rows=5000, fraud_rate=0.05, seed=1)
    assert {"amount", "merchant_category", "is_fraud"}.issubset(df.columns)
    assert df["is_fraud"].isin([0, 1]).all()
    # Realised fraud share should land near the target.
    assert 0.02 < df["is_fraud"].mean() < 0.09


def test_engineer_features_is_pure_and_rowwise():
    df = generate(rows=100, fraud_rate=0.1, seed=2)
    eng = engineer_features(df)
    # Original untouched, new columns present.
    assert "log_amount" not in df.columns
    for col in ["log_amount", "is_night", "is_weekend", "velocity_ratio"]:
        assert col in eng.columns
    # Row-wise: a single-row frame yields identical values to the full frame.
    single = engineer_features(df.iloc[[0]])
    assert single["log_amount"].iloc[0] == pytest.approx(eng["log_amount"].iloc[0])


def test_threshold_tuning_beats_default():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.05, 0.9, 0.8, 0.3, 0.6, 0.15, 0.25, 0.7])
    thr, fbeta = tune_threshold(y, p)
    assert 0 < thr < 1
    assert evaluate(y, p, thr)["fbeta"] >= evaluate(y, p, 0.5)["fbeta"]


def test_train_produces_usable_artifacts(dataset):
    data_path, out_dir = dataset
    meta = train(data_path, str(out_dir), use_smote=False)

    assert os.path.exists(out_dir / MODEL_FILE)
    assert os.path.exists(out_dir / METADATA_FILE)
    assert os.path.exists(out_dir / BACKGROUND_FILE)

    # Model must be meaningfully better than random on the held-out test set.
    assert meta["test_metrics"]["roc_auc"] > 0.75
    assert meta["test_metrics"]["pr_auc"] > meta["fraud_rate"]
    assert 0.0 < meta["threshold"] < 1.0

    with open(out_dir / METADATA_FILE) as f:
        on_disk = json.load(f)
    assert on_disk["model_name"] in {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }


def test_saved_model_scores_single_transaction(dataset):
    _, out_dir = dataset
    pipe = joblib.load(out_dir / MODEL_FILE)
    with open(out_dir / METADATA_FILE) as f:
        meta = json.load(f)
    df = engineer_features(generate(rows=5, fraud_rate=0.5, seed=99))
    X = df[meta["feature_columns"]]
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (5,)
    assert ((0.0 <= proba) & (proba <= 1.0)).all()


def test_shap_explainer(dataset):
    _, out_dir = dataset
    pipe = joblib.load(out_dir / MODEL_FILE)
    background = joblib.load(out_dir / BACKGROUND_FILE)
    with open(out_dir / METADATA_FILE) as f:
        meta = json.load(f)
    from ml.explain import FraudExplainer

    explainer = FraudExplainer(pipe, background)
    df = engineer_features(generate(rows=1, fraud_rate=0.9, seed=3))
    result = explainer.explain(df[meta["feature_columns"]], top_k=5)
    assert "base_value" in result
    assert len(result["contributions"]) == 5
    assert all("shap_value" in c for c in result["contributions"])
