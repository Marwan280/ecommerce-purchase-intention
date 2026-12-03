"""Member 4 entry point for the unfitted tree classifiers."""

from collections.abc import Mapping

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def build_tree_models(config: Mapping) -> dict[str, DecisionTreeClassifier | RandomForestClassifier]:
    seed = config["experiment_seed"]
    models = config["models"]
    return {
        "decision_tree": DecisionTreeClassifier(random_state=seed, **models["decision_tree"]),
        "random_forest": RandomForestClassifier(random_state=seed, **models["random_forest"]),
    }
