"""Load our fitted pipelines and score one session through the training transforms."""

from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data import SESSION_COLUMNS, session_frame


def load_pipeline(path: Path) -> Pipeline:
    """Load only a trusted pipeline produced by the team."""
    pipeline = joblib.load(path)
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a fitted scikit-learn Pipeline artifact.")
    check_is_fitted(pipeline)
    if tuple(getattr(pipeline, "feature_names_in_", ())) != SESSION_COLUMNS:
        raise ValueError("Pipeline input columns do not match the session contract.")
    return pipeline


def predict_purchase(pipeline: Pipeline, session: Mapping[str, object]) -> float:
    """Return the fitted classifier's probability for Revenue=True."""
    frame = session_frame(session)
    classes = list(pipeline.classes_)
    if sorted(classes) != [False, True]:
        raise ValueError("Expected two purchase classes: False and True.")
    positive_index = classes.index(True)
    probability = float(pipeline.predict_proba(frame)[0, positive_index])
    if not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The purchase pipeline returned an invalid probability.")
    return probability


def predict_purchase_label(pipeline: Pipeline, session: Mapping[str, object], *, threshold: float) -> bool:
    """Apply the validation-selected cutoff to a purchase probability."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    return predict_purchase(pipeline, session) >= threshold
