"""Member 4: tune, compare and package the three purchase classifiers."""

from __future__ import annotations

import argparse
import json
import platform
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.baseline import build_baseline
from src.classification import build_tree_models
from src.config import load_config, repo_path
from src.data import SESSION_COLUMNS
from src.evaluate import evaluate_predictions
from src.predict import load_pipeline, predict_purchase, predict_purchase_label
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices


def _pipeline(preprocessor, estimator):
    """Keep every learned transformation inside CV, preventing fold leakage."""
    return Pipeline([("preprocessing", preprocessor), ("model", estimator)])


def _search_spaces(config):
    """Small, documented grids that also compare no weighting with balanced weights."""
    trees = build_tree_models(config)
    return {
        "logistic_regression": (
            build_baseline(config),
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
            True,
        ),
        "decision_tree": (
            trees["decision_tree"],
            {
                "model__max_depth": [None, 6, 12],
                "model__min_samples_leaf": [1, 5, 20],
                "model__class_weight": [None, "balanced"],
            },
            False,
        ),
        "random_forest": (
            trees["random_forest"],
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 5],
                "model__class_weight": [None, "balanced"],
            },
            False,
        ),
    }


def _best_f1_threshold(labels, probabilities):
    """Choose a threshold on validation only; ties prefer precision, then higher cutoff."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=precision + recall > 0)
    best = np.lexsort((thresholds, precision, f1))[-1]
    return float(thresholds[best])


def _validation_errors(frame, labels, probabilities, threshold):
    predicted = probabilities >= threshold
    errors = frame.copy()
    errors.insert(0, "source_row", frame.index)
    errors["actual_Revenue"] = np.asarray(labels, dtype=bool)
    errors["predicted_Revenue"] = predicted
    errors["purchase_probability"] = probabilities
    errors["error_type"] = np.select(
        [~predicted & errors["actual_Revenue"], predicted & ~errors["actual_Revenue"]],
        ["false_negative", "false_positive"], default="correct",
    )
    return errors.loc[errors["error_type"] != "correct"].sort_values(
        "purchase_probability", ascending=False
    )


def _write_plots(comparison, test_metrics, importance, output):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    names = comparison["model"].tolist()
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    for metric in ("roc_auc", "average_precision", "f1"):
        ax.plot(x, comparison[metric], marker="o", label=metric.replace("_", " ").upper())
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1), ylabel="Score", title="Validation comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "member4_model_comparison.png", dpi=160)
    plt.close(fig)

    matrix = np.asarray(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], xticklabels=["No purchase", "Purchase"],
           yticks=[0, 1], yticklabels=["No purchase", "Purchase"],
           xlabel="Predicted", ylabel="Actual", title="Selected model: test confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output / "member4_test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    top = importance.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set(xlabel="Decrease in validation average precision after shuffling",
           title="Permutation importance (validation only)")
    fig.tight_layout()
    fig.savefig(output / "member4_feature_importance.png", dpi=160)
    plt.close(fig)


def run_member4_experiment(config=None, output_dir=None, *, jobs=1):
    """Run CV tuning on train, choose on validation, and evaluate the winner once on test."""
    config = load_config() if config is None else config
    output = repo_path("experiments/local/member4") if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    sessions = load_and_clean_data(config)
    partitions = split_indices(sessions, config)
    features = sessions.loc[:, list(SESSION_COLUMNS)]
    labels = sessions[config["dataset"]["target"]].astype(bool)
    train_x, train_y = features.loc[partitions["train"]], labels.loc[partitions["train"]]
    validation_x = features.loc[partitions["validation"]]
    validation_y = labels.loc[partitions["validation"]]
    test_x, test_y = features.loc[partitions["test"]], labels.loc[partitions["test"]]
    settings = config["preprocessing"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config["experiment_seed"])

    baseline = _pipeline(
        build_preprocessor(
            scale_numeric=True,
            scaler_type=settings["scaler_type"],
            log_transform_skewed=settings["log_transform_skewed"],
            include_page_values=False,
        ),
        build_baseline(config),
    )
    baseline.fit(train_x, train_y)
    baseline_probabilities = baseline.predict_proba(validation_x)[:, list(baseline.classes_).index(True)]
    baseline_validation = {
        "threshold": 0.5,
        **evaluate_predictions(validation_y, baseline_probabilities, threshold=0.5),
    }

    fitted = {}
    comparison_rows = []
    cv_search_rows = []
    for name, (estimator, grid, scale_numeric) in _search_spaces(config).items():
        preprocessing = build_preprocessor(
            scale_numeric=scale_numeric,
            scaler_type=settings["scaler_type"],
            log_transform_skewed=settings["log_transform_skewed"],
            include_page_values=False,
        )
        search = GridSearchCV(
            _pipeline(preprocessing, estimator), grid, scoring="average_precision",
            cv=cv, n_jobs=jobs, refit=True, return_train_score=False, error_score="raise",
        )
        start = perf_counter()
        search.fit(train_x, train_y)
        tuning_seconds = perf_counter() - start
        for params, cv_score, std_score in zip(
            search.cv_results_["params"], search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"], strict=True,
        ):
            cv_search_rows.append({"model": name, "class_weight": params["model__class_weight"],
                                   "mean_cv_average_precision": float(cv_score),
                                   "std_cv_average_precision": float(std_score), **params})
        probabilities = search.predict_proba(validation_x)[:, list(search.classes_).index(True)]
        threshold = _best_f1_threshold(validation_y, probabilities)
        metrics = evaluate_predictions(validation_y, probabilities, threshold=threshold)
        fitted[name] = {"pipeline": search.best_estimator_, "threshold": threshold,
                        "validation_probabilities": probabilities}
        comparison_rows.append({"model": name, "best_cv_average_precision": float(search.best_score_),
                                "tuning_seconds": tuning_seconds, "threshold": threshold,
                                "best_params": search.best_params_, **metrics})

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["average_precision", "roc_auc", "f1"], ascending=False
    ).reset_index(drop=True)
    cv_results = pd.DataFrame(cv_search_rows)
    cv_results["class_weight_label"] = cv_results["class_weight"].map(
        {None: "none", "balanced": "balanced"}
    )
    imbalance = cv_results.loc[cv_results.groupby(["model", "class_weight_label"])[
        "mean_cv_average_precision"].idxmax()].sort_values(["model", "class_weight_label"])
    winner_name = comparison.loc[0, "model"]
    winner = fitted[winner_name]
    permutation = permutation_importance(
        winner["pipeline"], validation_x, validation_y,
        scoring="average_precision", n_repeats=10, random_state=config["experiment_seed"], n_jobs=jobs,
    )
    importance = pd.DataFrame({"feature": SESSION_COLUMNS,
                               "importance_mean": permutation.importances_mean,
                               "importance_std": permutation.importances_std}).sort_values(
                                   "importance_mean", ascending=False)
    errors = _validation_errors(validation_x, validation_y, winner["validation_probabilities"],
                                winner["threshold"])

    positive_index = list(winner["pipeline"].classes_).index(True)
    test_probabilities = winner["pipeline"].predict_proba(test_x)[:, positive_index]
    test_metrics = evaluate_predictions(test_y, test_probabilities, threshold=winner["threshold"])

    comparison.to_csv(output / "model_comparison.csv", index=False)
    cv_results.to_csv(output / "cv_search_results.csv", index=False)
    imbalance.to_csv(output / "class_weight_comparison.csv", index=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    errors.to_csv(output / "validation_errors.csv", index=False)
    joblib_path = repo_path(config["artifacts"]["purchase_pipeline"])
    joblib_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path = repo_path(config["dataset"]["raw_path"])
    with dataset_path.open("rb") as stream:
        dataset_sha256 = file_digest(stream, "sha256").hexdigest()
    example_path = repo_path("app/example_session.json")
    example = json.loads(example_path.read_text(encoding="utf-8"))
    metadata = {
        "selected_model": winner_name,
        "selection_rule": "highest validation average precision; then ROC-AUC; then F1",
        "threshold": winner["threshold"],
        "threshold_rule": "maximize validation F1; ties prefer precision, then higher cutoff",
        "positive_class": True,
        "probability_meaning": "estimated probability that Revenue is True",
        "feature_order": list(SESSION_COLUMNS),
        "baseline_validation_at_0_5": baseline_validation,
        "validation_metrics": comparison.iloc[0].to_dict(),
        "test_metrics_once_after_selection": test_metrics,
        "test_rows": len(test_y),
        "dataset_sha256": dataset_sha256,
        "cleaned_rows": len(sessions),
        "split_rows": {name: len(rows) for name, rows in partitions.items()},
        "split_seed": config["split"]["seed"],
        "experiment_seed": config["experiment_seed"],
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "cv": "5-fold stratified CV on training rows; average precision; preprocessing fitted within each fold",
        "imbalance_comparison": "Grid searches compare class_weight=None and class_weight='balanced'",
    }
    _write_plots(comparison, test_metrics, importance, output)
    with TemporaryDirectory(prefix="purchase-pipeline-", dir=joblib_path.parent) as directory:
        staged_path = Path(directory) / joblib_path.name
        joblib.dump(winner["pipeline"], staged_path, compress=3)
        restored_pipeline = load_pipeline(staged_path)
        app_probability = predict_purchase(restored_pipeline, example)
        expected_probability = predict_purchase(winner["pipeline"], example)
        if not np.isclose(app_probability, expected_probability, rtol=0, atol=1e-12):
            raise ValueError("The saved purchase pipeline changed the shared example probability.")
        with staged_path.open("rb") as stream:
            artifact_checksum = file_digest(stream, "sha256").hexdigest()
        metadata["artifact_sha256"] = artifact_checksum
        metadata["app_example"] = {
            "input_file": "app/example_session.json",
            "probability": app_probability,
            "purchase_at_selected_threshold": predict_purchase_label(
                restored_pipeline, example, threshold=winner["threshold"],
            ),
        }
        (output / "model_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (output / "threshold.json").write_text(
            json.dumps({"threshold": winner["threshold"], "selected_model": winner_name,
                        "validation_rule": metadata["threshold_rule"],
                        "artifact_sha256": artifact_checksum}, indent=2) + "\n", encoding="utf-8",
        )
        staged_path.replace(joblib_path)
    return {"selected_model": winner_name, "artifact": str(joblib_path),
            "threshold": winner["threshold"], "test_metrics": test_metrics,
            "example_probability": app_probability, "dataset_sha256": dataset_sha256,
            "evidence_dir": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare the purchase classifiers.")
    parser.add_argument("--jobs", type=int, default=1, help="Worker processes for CV and importance.")
    args = parser.parse_args()
    try:
        print(json.dumps(run_member4_experiment(jobs=args.jobs), indent=2))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
