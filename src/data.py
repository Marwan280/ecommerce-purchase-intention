"""Raw CSV intake and the provisional Member 3 session contract."""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real

import pandas as pd

from src.config import load_config, repo_path


COUNTS = ("Administrative", "Informational", "ProductRelated")
DURATIONS = tuple(f"{column}_Duration" for column in COUNTS)
RATES = ("BounceRates", "ExitRates", "SpecialDay")
CATEGORY_CODES = ("OperatingSystems", "Browser", "Region", "TrafficType")
CHOICES = {
    "Month": ("Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "VisitorType": ("Returning_Visitor", "New_Visitor", "Other"),
}
SESSION_COLUMNS = (
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay", "Month",
    *CATEGORY_CODES, "VisitorType", "Weekend",
)


def load_sessions(config: Mapping) -> pd.DataFrame:
    """Read the UCI CSV without cleaning it. Preserve zero-based source row IDs."""
    dataset = config["dataset"]
    path = repo_path(dataset["raw_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing at {dataset['raw_path']}. See data/README.md.")
    sessions = pd.read_csv(path)
    target = dataset["target"]
    expected = {*SESSION_COLUMNS, "PageValues", target}
    missing = sorted(expected - set(sessions.columns))
    extra = sorted(set(sessions.columns) - expected)
    if missing or extra:
        raise ValueError(f"Raw CSV columns differ from the UCI schema. Missing: {missing}. Extra: {extra}.")
    if not pd.api.types.is_bool_dtype(sessions[target]) or sessions[target].isna().any():
        raise ValueError(f"{target} must contain Boolean TRUE/FALSE values without missing labels.")
    return sessions.rename_axis("source_row")


def session_frame(session: Mapping[str, object]) -> pd.DataFrame:
    """Validate one app input and return an ordered, one-row pandas DataFrame."""
    missing = sorted(set(SESSION_COLUMNS) - session.keys())
    extra = sorted(session.keys() - set(SESSION_COLUMNS))
    if missing or extra:
        raise ValueError(f"Session columns differ from the input contract. Missing: {missing}. Extra: {extra}.")

    for column in COUNTS + CATEGORY_CODES:
        value = session[column]
        minimum = int(column in CATEGORY_CODES)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{column} must be an integer of at least {minimum}.")

    for column in DURATIONS + RATES:
        value = session[column]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError(f"{column} must be a finite, nonnegative number.")
        if column in RATES and value > 1:
            raise ValueError(f"{column} must be between 0 and 1.")

    for column, choices in CHOICES.items():
        if session[column] not in choices:
            raise ValueError(f"{column} must be one of: {', '.join(choices)}.")
    if not isinstance(session["Weekend"], bool):
        raise ValueError("Weekend must be a Boolean.")
    return pd.DataFrame([session], columns=SESSION_COLUMNS)


if __name__ == "__main__":
    try:
        raw_sessions = load_sessions(load_config())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Validated the UCI CSV header and target for {len(raw_sessions):,} sessions.")
