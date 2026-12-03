"""Member 5 entry point for supervised feature selection with Member 4."""

from collections.abc import Mapping

from sklearn.base import TransformerMixin


def build_selector(config: Mapping) -> TransformerMixin:
    """Return an unfitted selector for a classification pipeline after preprocessing."""
    raise NotImplementedError("Member 5 owns the full vs. selected feature comparison.")
