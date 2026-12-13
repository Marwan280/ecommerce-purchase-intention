"""Raw CSV intake and the provisional Member 3 session contract."""

from collections.abc import Mapping
from csv import reader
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
PAGE_VALUE = "PageValues"
# Keep raw counts and durations within the browser's safe-integer range.
MAX_SESSION_NUMBER = 2**53 - 1
SESSION_COLUMNS = (
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay", "Month",
    *CATEGORY_CODES, "VisitorType", "Weekend",
)


def validate_required_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Require a DataFrame with unique column names and the requested fields."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Sessions must be provided as a pandas DataFrame.")
    duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f"Duplicate column names: {duplicates}")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def normalize_target_values(values: pd.Series) -> pd.Series:
    """Accept explicit Boolean or binary labels and reject missing labels."""
    tokens = values.astype("string").str.strip().str.lower()
    normalized = tokens.map({
        "true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False,
    })
    invalid = normalized.isna()
    if invalid.any():
        examples = values[invalid].head(10).tolist()
        raise ValueError(f"{values.name} must contain Boolean TRUE/FALSE or 1/0 labels. Invalid: {examples}")
    return normalized.astype(bool)


def load_sessions(config: Mapping) -> pd.DataFrame:
    """Validate raw CSV fields and labels while preserving zero-based source row IDs."""
    dataset = config["dataset"]
    path = repo_path(dataset["raw_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing at {dataset['raw_path']}. See data/README.md.")
    target = dataset["target"]
    required = (*SESSION_COLUMNS, PAGE_VALUE, target)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next((row for row in reader(stream) if row), [])
        validate_required_columns(pd.DataFrame(columns=header), required)
        extra = sorted(set(header) - set(required))
        if extra:
            raise ValueError(f"Raw CSV columns differ from the UCI schema. Extra: {extra}.")
        stream.seek(0)
        sessions = pd.read_csv(stream, dtype={target: "string"})
    sessions[target] = normalize_target_values(sessions[target])
    return sessions.rename_axis("source_row")


class SessionFieldError(ValueError):
    """A validation error tied to a single input field."""

    def __init__(self, column: str, detail: str):
        self.column = column
        self.detail = detail
        super().__init__(f"{column} {detail}")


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
            raise SessionFieldError(column, f"must be an integer of at least {minimum}.")
        if value > MAX_SESSION_NUMBER:
            raise SessionFieldError(column, "is too large.")

    for column in DURATIONS + RATES:
        value = session[column]
        if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
            raise SessionFieldError(column, "must be a finite, nonnegative number.")
        if value > MAX_SESSION_NUMBER:
            raise SessionFieldError(column, "is too large.")
        if not isfinite(value):
            raise SessionFieldError(column, "must be a finite, nonnegative number.")
        if column in RATES and value > 1:
            raise SessionFieldError(column, "must be between 0 and 1.")

    for column, choices in CHOICES.items():
        if session[column] not in choices:
            raise SessionFieldError(column, f"must be one of: {', '.join(choices)}.")
    if not isinstance(session["Weekend"], bool):
        raise SessionFieldError("Weekend", "must be a Boolean.")
    return pd.DataFrame([session], columns=SESSION_COLUMNS)


if __name__ == "__main__":
    try:
        raw_sessions = load_sessions(load_config())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Validated the UCI CSV header and target for {len(raw_sessions):,} sessions.")
