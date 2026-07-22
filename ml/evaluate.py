"""Evaluation metrics and threshold tuning.

Fraud is a rare-positive problem, so accuracy is meaningless. We rank models by
PR-AUC (average precision) and choose the operating threshold that maximises a
recall-weighted F-beta — catching fraud matters more than the occasional false
alarm, but not infinitely more.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import FBETA


def tune_threshold(y_true, y_proba, beta: float = FBETA) -> tuple[float, float]:
    """Return (threshold, best_fbeta) maximising F-beta over the PR curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision/recall have one more element than thresholds; align them.
    precision, recall = precision[:-1], recall[:-1]
    denom = (beta**2 * precision) + recall
    with np.errstate(divide="ignore", invalid="ignore"):
        fbeta = np.where(denom > 0, (1 + beta**2) * precision * recall / denom, 0.0)
    if len(fbeta) == 0:
        return 0.5, 0.0
    best = int(np.argmax(fbeta))
    return float(thresholds[best]), float(fbeta[best])


def evaluate(y_true, y_proba, threshold: float) -> dict:
    """Compute the full metric bundle at a given decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fbeta": float(fbeta_score(y_true, y_pred, beta=FBETA, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
