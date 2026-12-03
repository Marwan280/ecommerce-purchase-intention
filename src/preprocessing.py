"""Member 3 entry points for reproducible splitting and preprocessing."""

from collections.abc import Mapping
from hashlib import file_digest
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.config import repo_path
from src.data import (
    CATEGORY_CODES, COUNTS, DURATIONS, PAGE_VALUE, RATES, SESSION_COLUMNS, load_sessions,
    normalize_target_values, validate_required_columns,
)


OFFLINE_COLUMNS = (*SESSION_COLUMNS, PAGE_VALUE)
RAW_NUMERIC = (
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", PAGE_VALUE, "SpecialDay",
)
TEXT_CATEGORIES = ("Month", "VisitorType")
ENGINEERED = (
    "TotalPages", "TotalDuration", "AvgDurationPerPage", "ProductPageRatio",
    "ProductDurationRatio", "BounceToExitRatio", "HasPageValue", "IsReturningVisitor",
)
SKEWED = (*COUNTS, *DURATIONS, PAGE_VALUE, "TotalPages", "TotalDuration",
          "AvgDurationPerPage", "BounceToExitRatio")
WEEKEND_VALUES = {
    "true": 1.0, "1": 1.0, "1.0": 1.0, "yes": 1.0,
    "false": 0.0, "0": 0.0, "0.0": 0.0, "no": 0.0,
}


def _weekend(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.lower().map(WEEKEND_VALUES).astype(float)


def _numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").astype(float)


def _domain_masks(column: str, values: pd.Series) -> dict[str, pd.Series]:
    finite = np.isfinite(values)
    masks = {"nonfinite": values.notna() & ~finite}
    if column in RATES:
        masks["outside_[0.0,1.0]"] = finite & ~values.between(0, 1)
    elif column in CATEGORY_CODES:
        masks["not_positive_integer"] = finite & ((values < 1) | values.ne(values.round()))
    else:
        masks["negative"] = finite & (values < 0)
        if column in COUNTS:
            masks["fractional"] = finite & values.ne(values.round())
    return masks


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.mask(denominator.eq(0))


class SessionFeatureEngineer(TransformerMixin, BaseEstimator):
    """Clean row inputs and derive session features independently of Revenue."""

    def __init__(self, *, log_transform_skewed: bool = True, include_page_values: bool = False):
        self.log_transform_skewed = log_transform_skewed
        self.include_page_values = include_page_values

    def fit(self, X, y=None):
        validate_required_columns(X, OFFLINE_COLUMNS if self.include_page_values else SESSION_COLUMNS)
        return self

    def transform(self, X):
        required = OFFLINE_COLUMNS if self.include_page_values else SESSION_COLUMNS
        validate_required_columns(X, required)
        frame = X.loc[:, list(required)].copy()
        for column in (*RAW_NUMERIC, *CATEGORY_CODES):
            if column in frame:
                values = _numeric(frame[column])
                invalid = pd.DataFrame(_domain_masks(column, values)).any(axis=1)
                frame[column] = values.mask(invalid)

        frame["Weekend"] = _weekend(frame["Weekend"])
        for column in TEXT_CATEGORIES:
            values = frame[column].astype("string").str.strip()
            frame[column] = values.astype(object).where(values.notna() & values.ne(""), np.nan)

        pages = frame[list(COUNTS)].sum(axis=1, skipna=False)
        duration = frame[list(DURATIONS)].sum(axis=1, skipna=False)
        frame["TotalPages"] = pages
        frame["TotalDuration"] = duration
        frame["AvgDurationPerPage"] = _ratio(duration, pages)
        frame["ProductPageRatio"] = _ratio(frame["ProductRelated"], pages).clip(0, 1)
        frame["ProductDurationRatio"] = _ratio(frame["ProductRelated_Duration"], duration).clip(0, 1)
        frame["BounceToExitRatio"] = _ratio(frame["BounceRates"], frame["ExitRates"])
        if self.include_page_values:
            page_values = frame[PAGE_VALUE]
            frame["HasPageValue"] = page_values.gt(0).astype(float).where(page_values.notna())
        visitor = frame["VisitorType"]
        frame["IsReturningVisitor"] = visitor.eq("Returning_Visitor").astype(float).where(visitor.notna())
        derived = [column for column in ENGINEERED if column in frame]
        frame[derived] = frame[derived].replace([np.inf, -np.inf], np.nan)
        if self.log_transform_skewed:
            columns = [column for column in SKEWED if column in frame]
            frame[columns] = np.log1p(frame[columns])
        return frame

    def get_feature_names_out(self, input_features=None):
        columns = (*OFFLINE_COLUMNS, *ENGINEERED)
        if not self.include_page_values:
            columns = tuple(column for column in columns if column not in (PAGE_VALUE, "HasPageValue"))
        return np.asarray(columns, dtype=object)


def split_indices(sessions: pd.DataFrame, config: Mapping) -> dict[str, pd.Index]:
    """Stratify stable source row IDs after the agreed deterministic cleaning."""
    settings = config["split"]
    validation_fraction = settings["validation_fraction"]
    test_fraction = settings["test_fraction"]
    if not 0 < validation_fraction < 1 - test_fraction < 1:
        raise ValueError("Train, validation and test fractions must all be positive.")
    if not sessions.index.is_unique:
        raise ValueError("Source row IDs must be unique before splitting.")

    target = normalize_target_values(sessions[config["dataset"]["target"]])
    counts = target.value_counts()
    if len(counts) != 2 or counts.min() < 4:
        raise ValueError("Both Revenue classes must have at least four rows for stratification.")
    holdout_fraction = validation_fraction + test_fraction
    train, holdout = train_test_split(
        sessions.index, test_size=holdout_fraction, stratify=target, random_state=settings["seed"]
    )
    validation, test = train_test_split(
        holdout,
        test_size=test_fraction / holdout_fraction,
        stratify=target.loc[holdout],
        random_state=settings["seed"],
    )
    if any(target.loc[rows].nunique() != 2 for rows in (train, validation, test)):
        raise ValueError("Each partition needs both Revenue classes. Check the split sizes and class counts.")
    return {"train": train, "validation": validation, "test": test}


def _categorical_pipeline(missing_value: str | int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=missing_value, keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def build_preprocessor(
    *,
    scale_numeric: bool,
    scaler_type: Literal["robust", "standard"] = "robust",
    log_transform_skewed: bool = True,
    include_page_values: bool = False,
) -> ColumnTransformer:
    """Return an unfitted transformer for app inputs or the offline archive schema."""
    if scaler_type not in {"robust", "standard"}:
        raise ValueError("scaler_type must be 'robust' or 'standard'.")
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    numeric_columns = (*RAW_NUMERIC, *ENGINEERED, "Weekend")
    if not include_page_values:
        numeric_columns = tuple(col for col in numeric_columns if col not in (PAGE_VALUE, "HasPageValue"))
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", scaler if scale_numeric else "passthrough"),
    ])
    encode = ColumnTransformer([
        ("num", numeric, list(numeric_columns)),
        ("cat_text", _categorical_pipeline("__MISSING__"), list(TEXT_CATEGORIES)),
        ("cat_id", _categorical_pipeline(-1), list(CATEGORY_CODES)),
    ], verbose_feature_names_out=False)
    sessions = Pipeline([
        ("features", SessionFeatureEngineer(
            log_transform_skewed=log_transform_skewed, include_page_values=include_page_values,
        )),
        ("encode", encode),
    ])
    columns = OFFLINE_COLUMNS if include_page_values else SESSION_COLUMNS
    return ColumnTransformer([("session", sessions, list(columns))], verbose_feature_names_out=False)


def _iqr_summary(values: pd.Series) -> dict:
    values = values[np.isfinite(values)]
    if values.empty:
        return dict(
            q1=None, q3=None, lower_fence=None, upper_fence=None,
            lower_outliers=0, upper_outliers=0, iqr_candidate_count=0,
        )
    q1, q3 = values.quantile([0.25, 0.75])
    spread = 1.5 * (q3 - q1)
    lower, upper = q1 - spread, q3 + spread
    below, above = int((values < lower).sum()), int((values > upper).sum())
    return dict(
        q1=float(q1), q3=float(q3), lower_fence=float(lower), upper_fence=float(upper),
        lower_outliers=below, upper_outliers=above, iqr_candidate_count=below + above,
    )


def generate_data_quality_report(sessions: pd.DataFrame, *, target: str = "Revenue") -> dict:
    """Audit source data before deduplication. IQR flags leave valid rows eligible."""
    columns = (*OFFLINE_COLUMNS, target)
    validate_required_columns(sessions, columns)
    labels = normalize_target_values(sessions[target])
    raw = sessions.loc[:, list(columns)].assign(**{target: labels})
    missing = raw.isna()
    for column in (*TEXT_CATEGORIES, "Weekend"):
        blank = raw[column].astype("string").str.strip().eq("").fillna(False)
        missing[column] |= blank
    numeric = {column: _numeric(raw[column]) for column in (*RAW_NUMERIC, *CATEGORY_CODES)}
    violations = {
        f"{column}:{reason}": int(mask.sum())
        for column, values in numeric.items()
        for reason, mask in _domain_masks(column, values).items()
    }
    violations["Weekend:unrecognized_value"] = int((~missing["Weekend"] & _weekend(raw["Weekend"]).isna()).sum())
    return {
        "row_count_before_deduplication": len(raw),
        "column_count": len(columns),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "missing_values_by_column": {column: int(count) for column, count in missing.sum().items()},
        "total_missing_values": int(missing.to_numpy().sum()),
        "numeric_conversion_failures": {
            column: int((raw[column].notna() & values.isna()).sum())
            for column, values in numeric.items()
        },
        "domain_violations": violations,
        "revenue_class_counts": {str(label): int(count) for label, count in labels.value_counts().items()},
        "iqr_outlier_candidates": {column: _iqr_summary(numeric[column]) for column in RAW_NUMERIC},
        "outlier_policy": "Review IQR flags and retain valid outliers. Impute values outside their domains.",
    }


def load_and_clean_data(config: Mapping) -> pd.DataFrame:
    """Keep the first exact match across the source fields and normalized label."""
    return _deduplicate(load_sessions(config), config)


def _deduplicate(sessions: pd.DataFrame, config: Mapping) -> pd.DataFrame:
    if config["preprocessing"]["drop_duplicates"]:
        return sessions.drop_duplicates(subset=[*OFFLINE_COLUMNS, config["dataset"]["target"]])
    return sessions


def _check_finite(matrix: np.ndarray) -> np.ndarray:
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced NaN or infinite values.")
    return matrix


def fit_and_package_artifacts(
    config: Mapping,
    *,
    output_dir: str | Path | None = None,
) -> dict:
    """Regenerate the quality report, fixed partitions, and preprocessing bundle."""
    output = repo_path("data/processed") if output_dir is None else Path(output_dir)
    settings = config["preprocessing"]
    target = config["dataset"]["target"]
    raw = load_sessions(config)
    audit = generate_data_quality_report(raw, target=target)
    audit["deduplication_enabled"] = settings["drop_duplicates"]
    sessions = _deduplicate(raw, config)
    partitions = split_indices(sessions, config)
    columns = OFFLINE_COLUMNS if settings["include_page_values"] else SESSION_COLUMNS
    features = sessions.loc[:, list(columns)]
    labels = sessions[target]
    preprocessor = build_preprocessor(
        scale_numeric=True,
        scaler_type=settings["scaler_type"],
        log_transform_skewed=settings["log_transform_skewed"],
        include_page_values=settings["include_page_values"],
    )
    preprocessor.fit(features.loc[partitions["train"]])
    feature_names = preprocessor.get_feature_names_out().tolist()
    matrices = {}
    ids = {}
    distributions = {}
    for name, rows in partitions.items():
        suffix = "val" if name == "validation" else name
        split_labels = labels.loc[rows]
        matrices[f"X_{suffix}"] = _check_finite(preprocessor.transform(features.loc[rows]))
        matrices[f"y_{suffix}"] = split_labels.to_numpy(dtype=int)
        ids[f"{suffix}_row_ids"] = rows.tolist()
        distributions[name] = {
            "counts": {str(label): int(count) for label, count in split_labels.value_counts().items()},
            "proportions": {
                str(label): round(proportion, 6)
                for label, proportion in split_labels.value_counts(normalize=True).items()
            },
        }
    with repo_path(config["dataset"]["raw_path"]).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    split = config["split"]
    ratios = (1 - (split["validation_fraction"] + split["test_fraction"]),
              split["validation_fraction"], split["test_fraction"])
    manifest = {
        "raw_sha256": checksum,
        "cleaning_revision": "normalize_revenue_keep_first_exact_row_v1",
        "deduplication_enabled": settings["drop_duplicates"],
        "random_seed": split["seed"],
        "strategy": "stratify_train_holdout_then_validation_test",
        "split_ratios": ratios,
        "counts": {"train": len(partitions["train"]), "val": len(partitions["validation"]),
                   "test": len(partitions["test"])},
        "revenue_distribution": distributions,
        **ids,
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("data_quality_report.json", audit), ("splits.json", manifest)):
        (output / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        output / "processed_splits.npz", feature_names=np.asarray(feature_names, dtype=str), **matrices,
    )
    joblib.dump({
        "pipeline": preprocessor,
        "feature_names": feature_names,
        "schema": {
            "raw_feature_cols": columns, "target_col": target,
            "random_seed": split["seed"], "split_ratios": ratios,
        },
        **settings,
    }, output / "preprocessing_bundle.joblib")
    return {
        "output_dir": str(output),
        "rows_after_deduplication": len(sessions),
        "shapes": {key: matrix.shape for key, matrix in matrices.items() if key.startswith("X_")},
    }


def transform_new_inputs(
    records: Mapping | list[dict] | pd.DataFrame,
    bundle_path: str | Path | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Apply a trusted fitted bundle to one or more sessions with optional fields."""
    if isinstance(records, pd.DataFrame):
        frame = records
    elif isinstance(records, Mapping):
        frame = pd.DataFrame([dict(records)])
    elif isinstance(records, list) and all(isinstance(record, dict) for record in records):
        frame = pd.DataFrame(records)
    else:
        raise TypeError("Provide a mapping, a list of dictionaries, or a DataFrame.")
    validate_required_columns(frame, ())
    if len(frame) == 0:
        raise ValueError("At least one session is required.")
    path = repo_path("data/processed/preprocessing_bundle.joblib") if bundle_path is None else bundle_path
    bundle = joblib.load(path)
    columns = bundle["schema"]["raw_feature_cols"]
    unexpected = frame.columns.difference(columns, sort=False).tolist()
    if unexpected:
        raise ValueError(f"Unexpected input columns: {unexpected}")
    frame = frame.reindex(columns=columns)
    if frame.isna().all(axis=1).any():
        raise ValueError("Provide at least one feature value per session.")
    return _check_finite(bundle["pipeline"].transform(frame)), bundle["feature_names"]
