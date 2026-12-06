"""Shared binary-classification metrics used by Members 2 and 4."""

from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import normalize_target_values


class ClassificationMetrics(TypedDict):
    roc_auc: float
    average_precision: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


def evaluate_predictions(
    labels: Sequence[bool], probabilities: Sequence[float], *, threshold: float
) -> ClassificationMetrics:
    """Evaluate aligned labels/probabilities; average precision is our PR-AUC convention."""
    raw_labels = np.asarray(labels, dtype=object)
    scores = np.asarray(probabilities, dtype=float)
    if raw_labels.ndim != 1 or scores.ndim != 1 or len(raw_labels) != len(scores) or not len(raw_labels):
        raise ValueError("Labels and probabilities must be nonempty, aligned one-dimensional arrays.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    y_true = normalize_target_values(pd.Series(raw_labels, name="Revenue")).to_numpy()
    if np.unique(y_true).size != 2:
        raise ValueError("Evaluation requires both purchase classes.")
    predicted = scores >= threshold
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[False, True]).tolist(),
    }
