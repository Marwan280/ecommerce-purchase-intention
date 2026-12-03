"""Members 2 and 4 share a comparable classification evaluation interface."""

from collections.abc import Sequence
from typing import TypedDict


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
    """Evaluate aligned held-out rows at a threshold selected during development."""
    raise NotImplementedError("Members 2 and 4 own evaluation, threshold selection and error analysis.")
