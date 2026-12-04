
"""Member 2: Logistic Regression baseline training and evaluation."""

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.baseline import build_baseline
from src.config import load_config
from src.data import SESSION_COLUMNS
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices


def train_baseline():
    config = load_config()
    sessions = load_and_clean_data(config)
    partitions = split_indices(sessions, config)

    X = sessions.loc[:, list(SESSION_COLUMNS)]
    y = sessions[config["dataset"]["target"]]

    settings = config["preprocessing"]

    model = Pipeline([
        (
            "preprocessing",
            build_preprocessor(
                scale_numeric=True,
                scaler_type=settings["scaler_type"],
                log_transform_skewed=settings["log_transform_skewed"],
                include_page_values=False,
            ),
        ),
        ("model", build_baseline(config)),
    ])

    model.fit(X.loc[partitions["train"]], y.loc[partitions["train"]])

    return model, X, y, partitions


def evaluate_baseline(model, X, y, rows):
    actual = y.loc[rows]
    probabilities = model.predict_proba(X.loc[rows])[:, 1]
    predictions = model.predict(X.loc[rows])

    results = {
        "ROC-AUC": roc_auc_score(actual, probabilities),
        "PR-AUC": average_precision_score(actual, probabilities),
        "Precision": precision_score(actual, predictions, zero_division=0),
        "Recall": recall_score(actual, predictions, zero_division=0),
        "F1-score": f1_score(actual, predictions, zero_division=0),
        "Confusion Matrix": confusion_matrix(actual, predictions),
    }

    return results



def get_error_examples(model, X, y, rows, threshold=0.2):
    actual = y.loc[rows]
    probabilities = model.predict_proba(X.loc[rows])[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    errors = X.loc[rows].copy()
    errors["Actual"] = actual.astype(int)
    errors["Predicted"] = predictions
    errors["Purchase_Probability"] = probabilities

    false_positives = errors[
        (errors["Actual"] == 0) & (errors["Predicted"] == 1)
    ]

    false_negatives = errors[
        (errors["Actual"] == 1) & (errors["Predicted"] == 0)
    ]

    return false_positives, false_negatives



if __name__ == "__main__":
    model, X, y, partitions = train_baseline()

    validation_rows = partitions["validation"]
    actual = y.loc[validation_rows]
    probabilities = model.predict_proba(X.loc[validation_rows])[:, 1]

    print("Threshold Analysis")

    for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
        predictions = (probabilities >= threshold).astype(int)

        print(f"\nThreshold: {threshold}")
        print("Precision:", precision_score(actual, predictions, zero_division=0))
        print("Recall:", recall_score(actual, predictions, zero_division=0))
        print("F1-score:", f1_score(actual, predictions, zero_division=0))

    false_positives, false_negatives = get_error_examples(
        model, X, y, validation_rows, threshold=0.2
    )

    print("\nFalse Positives:")
    print(false_positives.head(5).to_string())

    print("\nFalse Negatives:")
    print(false_negatives.head(5).to_string())

    print("\nTotal False Positives:", len(false_positives))
    print("Total False Negatives:", len(false_negatives))

    # Final evaluation on the untouched test set
    test_rows = partitions["test"]
    test_actual = y.loc[test_rows]
    test_probabilities = model.predict_proba(X.loc[test_rows])[:, 1]

    print("\nFinal Test Evaluation")

    print("ROC-AUC:", roc_auc_score(test_actual, test_probabilities))
    print("PR-AUC:", average_precision_score(test_actual, test_probabilities))

    for threshold in [0.5, 0.2]:
        test_predictions = (test_probabilities >= threshold).astype(int)

        print(f"\nThreshold: {threshold}")
        print("Precision:", precision_score(test_actual, test_predictions, zero_division=0))
        print("Recall:", recall_score(test_actual, test_predictions, zero_division=0))
        print("F1-score:", f1_score(test_actual, test_predictions, zero_division=0))
        print("Confusion Matrix:")
        print(confusion_matrix(test_actual, test_predictions))

