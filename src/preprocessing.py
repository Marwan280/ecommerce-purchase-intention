"""Member 3 entry points for reproducible splitting and preprocessing."""

from collections.abc import Mapping

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split


def split_indices(sessions: pd.DataFrame, config: Mapping) -> dict[str, pd.Index]:
    """Stratify stable source row IDs after the agreed deterministic cleaning."""
    settings = config["split"]
    validation_fraction = settings["validation_fraction"]
    test_fraction = settings["test_fraction"]
    if not 0 < validation_fraction < 1 - test_fraction < 1:
        raise ValueError("Train, validation and test fractions must all be positive.")
    if not sessions.index.is_unique:
        raise ValueError("Source row IDs must be unique before splitting.")

    target = sessions[config["dataset"]["target"]]
    development, test = train_test_split(
        sessions.index, test_size=test_fraction, stratify=target, random_state=settings["seed"]
    )
    train, validation = train_test_split(
        development,
        test_size=validation_fraction / (1 - test_fraction),
        stratify=target.loc[development],
        random_state=settings["seed"],
    )
    return {"train": train, "validation": validation, "test": test}


def build_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Return an unfitted transformer accepting SESSION_COLUMNS in their raw order."""
    raise NotImplementedError("Member 3 owns the shared feature engineering and preprocessing.")
