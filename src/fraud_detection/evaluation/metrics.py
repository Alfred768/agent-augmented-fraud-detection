from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def dollar_weighted_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amounts: np.ndarray,
) -> float:
    fraud_mask = np.asarray(y_true, dtype=int) == 1
    total_fraud_value = float(np.asarray(amounts, dtype=float)[fraud_mask].sum())
    if total_fraud_value <= 0:
        return float("nan")
    caught = fraud_mask & (np.asarray(y_pred, dtype=int) == 1)
    return float(np.asarray(amounts, dtype=float)[caught].sum() / total_fraud_value)


def evaluate_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    legitimate_count = int(tn + fp)
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
        "dollar_weighted_recall": dollar_weighted_recall(y_true, y_pred, amounts),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "predicted_positive_rate": float(y_pred.mean()),
        "fraud_prevalence": float(y_true.mean()),
        "specificity": float(tn / legitimate_count) if legitimate_count else float("nan"),
        "false_positive_rate": (
            float(fp / legitimate_count) if legitimate_count else float("nan")
        ),
    }
    legitimate = y_true == 0
    legitimate_value = float(amounts[legitimate].sum())
    metrics["legitimate_transaction_decline_rate"] = float(
        y_pred[legitimate].mean() if legitimate.any() else np.nan
    )
    metrics["legitimate_value_decline_rate"] = float(
        amounts[legitimate & (y_pred == 1)].sum() / legitimate_value
        if legitimate_value > 0
        else np.nan
    )
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
    return metrics


def select_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select the F1-maximizing threshold on validation data only."""
    candidates = np.unique(np.concatenate(([0.0], np.asarray(scores, dtype=float), [1.0])))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        value = f1_score(y_true, scores >= threshold, zero_division=0)
        if value > best_f1:
            best_f1 = float(value)
            best_threshold = float(threshold)
    return best_threshold


def select_operating_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    *,
    max_legitimate_value_decline_rate: float,
    min_precision: float,
) -> float:
    """Maximize fraud-value recall under explicit validation constraints."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    candidates = np.unique(
        np.concatenate(([np.nextafter(1.0, 2.0)], scores, [0.0]))
    )
    best: tuple[float, float, float] | None = None
    for threshold in candidates:
        predicted = scores >= threshold
        tp = int(np.sum(predicted & (y_true == 1)))
        fp = int(np.sum(predicted & (y_true == 0)))
        precision = tp / (tp + fp) if tp + fp else 1.0
        legitimate = y_true == 0
        legitimate_value = float(amounts[legitimate].sum())
        decline = (
            float(amounts[legitimate & predicted].sum() / legitimate_value)
            if legitimate_value > 0
            else 0.0
        )
        if precision < min_precision or decline > max_legitimate_value_decline_rate:
            continue
        value_recall = dollar_weighted_recall(y_true, predicted.astype(int), amounts)
        objective = -1.0 if np.isnan(value_recall) else value_recall
        candidate = (objective, precision, float(threshold))
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise ValueError("No threshold satisfies the declared validation constraints")
    return best[2]

