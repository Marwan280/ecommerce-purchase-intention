"""Proposed Member 3 entry point for evaluating changes to a session."""

from collections.abc import Mapping
from dataclasses import dataclass

from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class WhatIfResult:
    original_probability: float
    modified_probability: float
    probability_change: float


def compare_sessions(
    pipeline: Pipeline, original: Mapping[str, object], modified: Mapping[str, object]
) -> WhatIfResult:
    """Use predict_purchase twice. The change is modified minus original, on a 0–1 probability scale."""
    raise NotImplementedError("What-If Analysis implementation is pending.")
