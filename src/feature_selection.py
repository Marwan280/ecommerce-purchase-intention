"""Member 5: Supervised feature selection and Full vs. Selected comparison."""

from collections.abc import Mapping

import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.baseline import build_baseline
from src.classification import build_tree_models
from src.config import load_config
from src.data import SESSION_COLUMNS
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices


def build_selector(config: Mapping) -> TransformerMixin:
    """Return an unfitted supervised selector to place after preprocessing inside a Pipeline."""
    estimator = RandomForestClassifier(
        n_estimators=100,
        random_state=config["experiment_seed"],
        class_weight="balanced",
    )
    return SelectFromModel(estimator=estimator, threshold="median")


def compare_full_vs_selected(config: Mapping | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Compare Full vs. Selected eligible features across shared classifiers on validation."""
    cfg = load_config() if config is None else config
    sessions = load_and_clean_data(cfg)
    rows = split_indices(sessions, cfg)
    target = cfg["dataset"]["target"]
    settings = cfg["preprocessing"]

    X_train = sessions.loc[rows["train"], list(SESSION_COLUMNS)]
    y_train = sessions.loc[rows["train"], target]
    X_val = sessions.loc[rows["validation"], list(SESSION_COLUMNS)]
    y_val = sessions.loc[rows["validation"], target]

    tree_models = build_tree_models(cfg)
    models = {
        "logistic_regression": (build_baseline(cfg), True),
        "decision_tree": (tree_models["decision_tree"], False),
        "random_forest": (tree_models["random_forest"], False),
    }

    records = []
    selected_feature_names: list[str] = []

    for model_name, (estimator, scale_numeric) in models.items():
        for feature_mode in ("full", "selected"):
            preprocessor = build_preprocessor(
                scale_numeric=scale_numeric,
                scaler_type=settings["scaler_type"],
                log_transform_skewed=settings["log_transform_skewed"],
            )
            steps = [("preprocessing", preprocessor)]
            if feature_mode == "selected":
                steps.append(("selector", build_selector(cfg)))
            steps.append(("model", estimator))

            pipeline = Pipeline(steps)
            pipeline.fit(X_train, y_train)

            probs = pipeline.predict_proba(X_val)[:, 1]
            preds = probs >= 0.5

            if feature_mode == "selected":
                all_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
                mask = pipeline.named_steps["selector"].get_support()
                n_features = int(mask.sum())
                if model_name == "random_forest":
                    selected_feature_names = [str(name) for name in all_names[mask]]
            else:
                n_features = len(pipeline.named_steps["preprocessing"].get_feature_names_out())

            records.append(
                {
                    "model": model_name,
                    "feature_set": feature_mode,
                    "n_features": n_features,
                    "roc_auc": round(float(roc_auc_score(y_val, probs)), 4),
                    "pr_auc": round(float(average_precision_score(y_val, probs)), 4),
                    "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
                    "f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
                }
            )

    return pd.DataFrame(records), selected_feature_names


if __name__ == "__main__":
    comparison_df, selected_names = compare_full_vs_selected()
    print("=== Full vs. Selected Eligible Features (Validation Set) ===")
    print(comparison_df.to_string(index=False))
    print(f"\nSelected {len(selected_names)} features (top 15 shown):")
    for feat in selected_names[:15]:
        print(f" - {feat}")