"""Train, evaluate, and promote the best fraud model.

Pipeline:
    load CSV → engineer features → stratified split → for each candidate model
    {LogisticRegression, RandomForest, XGBoost, LightGBM} fit a
    (preprocess + estimator) Pipeline with class-imbalance handling → tune the
    threshold for F-beta on validation → rank by PR-AUC → refit the winner on
    train+val → evaluate on the held-out test set → persist artifacts.

Class imbalance is handled natively (class_weight / scale_pos_weight). SMOTE is
available via --smote for the tree models, applied *inside* a training-only
resampling step so it never touches validation/test data.

Usage:
    python -m ml.train --data data/transactions.csv --out ml/artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml.config import (
    BACKGROUND_FILE,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    METADATA_FILE,
    MODEL_FILE,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
)
from ml.evaluate import evaluate, tune_threshold
from ml.features import engineer_features, wrap_with_preprocessor


def _candidate_estimators(scale_pos_weight: float) -> dict:
    """Estimators keyed by name. Baselines first, then boosters."""
    estimators = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.5,
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    # Boosters are optional imports so the baselines still run if a wheel is
    # missing on some platform.
    try:
        from xgboost import XGBClassifier

        estimators["xgboost"] = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    except ImportError:
        print("  (xgboost unavailable — skipping)")
    try:
        from lightgbm import LGBMClassifier

        estimators["lightgbm"] = LGBMClassifier(
            n_estimators=500,
            num_leaves=48,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    except ImportError:
        print("  (lightgbm unavailable — skipping)")
    return estimators


def _fit_pipeline(name, estimator, X_train, y_train, use_smote):
    """Fit a preprocess+model pipeline, optionally SMOTE-resampling first."""
    pipe = wrap_with_preprocessor(estimator)
    if use_smote and name != "logistic_regression":
        # SMOTE needs a numeric matrix, so transform first, resample, then fit
        # the bare estimator. We rebuild an equivalent pipeline for serving by
        # keeping the fitted preprocessor.
        from imblearn.over_sampling import SMOTE

        pre = pipe.named_steps["preprocess"]
        Xt = pre.fit_transform(X_train)
        Xr, yr = SMOTE(random_state=RANDOM_STATE).fit_resample(Xt, y_train)
        estimator.fit(Xr, yr)
        # Reassemble: preprocessor already fitted, estimator fitted on resampled.
        pipe.steps[0] = ("preprocess", pre)
        pipe.steps[1] = ("model", estimator)
        return pipe
    pipe.fit(X_train, y_train)
    return pipe


def train(data_path: str, out_dir: str, use_smote: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading {data_path} ...")
    df = pd.read_csv(data_path)
    df = engineer_features(df)

    feature_cols = FEATURE_COLUMNS + ENGINEERED_FEATURES
    X = df[feature_cols]
    y = df[TARGET].astype(int)

    # 60/20/20 stratified train / val / test.
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE
    )
    pos, neg = int(y_train.sum()), int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)
    print(
        f"Split: train={len(X_train):,} val={len(X_val):,} test={len(X_test):,} | "
        f"train fraud={pos:,} ({pos / len(y_train):.3%}) | spw={scale_pos_weight:.1f}"
    )

    results = {}
    fitted = {}
    for name, estimator in _candidate_estimators(scale_pos_weight).items():
        t0 = time.time()
        pipe = _fit_pipeline(name, estimator, X_train, y_train, use_smote)
        val_proba = pipe.predict_proba(X_val)[:, 1]
        threshold, best_fbeta = tune_threshold(y_val, val_proba)
        metrics = evaluate(y_val, val_proba, threshold)
        results[name] = {**metrics, "fit_seconds": round(time.time() - t0, 1)}
        fitted[name] = (pipe, threshold)
        print(
            f"  {name:20s} PR-AUC={metrics['pr_auc']:.4f} "
            f"ROC-AUC={metrics['roc_auc']:.4f} "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"thr={threshold:.3f} ({results[name]['fit_seconds']}s)"
        )

    # Promote the best model by validation PR-AUC.
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_pipe, best_threshold = fitted[best_name]
    print(f"\nBest model: {best_name} (val PR-AUC={results[best_name]['pr_auc']:.4f})")

    # Refit winner on train+val for a stronger final model, keep threshold.
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    final_estimator = _candidate_estimators(scale_pos_weight)[best_name]
    final_pipe = _fit_pipeline(best_name, final_estimator, X_full, y_full, use_smote)

    test_proba = final_pipe.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_proba, best_threshold)
    print(
        f"Held-out test: PR-AUC={test_metrics['pr_auc']:.4f} "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} "
        f"P={test_metrics['precision']:.3f} R={test_metrics['recall']:.3f} "
        f"F{int(2)}={test_metrics['fbeta']:.3f}"
    )

    # --- persist artifacts ------------------------------------------------
    joblib.dump(final_pipe, os.path.join(out_dir, MODEL_FILE))

    # SHAP background sample (transformed later inside the explainer).
    background = X_full.sample(
        n=min(200, len(X_full)), random_state=RANDOM_STATE
    ).reset_index(drop=True)
    joblib.dump(background, os.path.join(out_dir, BACKGROUND_FILE))

    metadata = {
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": best_threshold,
        "fbeta_beta": 2.0,
        "feature_columns": feature_cols,
        "numeric_features": NUMERIC_FEATURES + ENGINEERED_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "smote": use_smote,
        "validation_metrics": results,
        "test_metrics": test_metrics,
        "n_rows": int(len(df)),
        "fraud_rate": float(y.mean()),
    }
    with open(os.path.join(out_dir, METADATA_FILE), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Artifacts written to {out_dir}/")
    return metadata


def main() -> None:
    p = argparse.ArgumentParser(description="Train fraud detection models.")
    p.add_argument("--data", default="data/transactions.csv")
    p.add_argument("--out", default="ml/artifacts")
    p.add_argument("--smote", action="store_true", help="Apply SMOTE to tree models")
    args = p.parse_args()
    train(args.data, args.out, use_smote=args.smote)


if __name__ == "__main__":
    main()
