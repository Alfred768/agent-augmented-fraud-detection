import numpy as np

from fraud_detection.evaluation.metrics import (
    dollar_weighted_recall,
    evaluate_scores,
    select_operating_threshold,
)


def test_dollar_weighted_recall_uses_fraud_value() -> None:
    y_true = np.array([1, 1, 0])
    y_pred = np.array([1, 0, 1])
    amounts = np.array([90.0, 10.0, 1_000.0])
    assert dollar_weighted_recall(y_true, y_pred, amounts) == 0.9


def test_evaluation_reports_confusion_counts() -> None:
    metrics = evaluate_scores(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.2, 0.8, 0.1]),
        np.array([100.0, 50.0, 20.0, 10.0]),
        threshold=0.5,
    )
    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["true_negative"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["false_positive_rate"] == 0.5


def test_operating_threshold_respects_legitimate_value_constraint() -> None:
    threshold = select_operating_threshold(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.6, 0.7, 0.1]),
        np.array([100.0, 50.0, 1_000.0, 10.0]),
        max_legitimate_value_decline_rate=0.01,
        min_precision=0.5,
    )
    assert threshold > 0.7

