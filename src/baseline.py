"""Member 2 entry point for the unfitted Logistic Regression baseline."""

from collections.abc import Mapping

from sklearn.linear_model import LogisticRegression


def build_baseline(config: Mapping) -> LogisticRegression:
    return LogisticRegression(
        random_state=config["experiment_seed"], **config["models"]["logistic_regression"]
    )
