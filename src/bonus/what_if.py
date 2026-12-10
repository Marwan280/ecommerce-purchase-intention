"""Evaluate two sessions with the same fitted purchase pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass

from sklearn.pipeline import Pipeline

from src.predict import predict_purchase


@dataclass(frozen=True)
class WhatIfResult:
    original_probability: float
    modified_probability: float
    probability_change: float


def compare_sessions(
    pipeline: Pipeline, original: Mapping[str, object], modified: Mapping[str, object]
) -> WhatIfResult:
    """Return both probabilities and the signed difference on the 0–1 scale."""
    original_probability = predict_purchase(pipeline, original)
    modified_probability = predict_purchase(pipeline, modified)
    return WhatIfResult(
        original_probability, modified_probability, modified_probability - original_probability,
    )
