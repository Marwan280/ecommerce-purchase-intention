"""Unit and integration tests for Member 5 segmentation and feature selection."""

import json
import unittest

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.config import load_config, repo_path
from src.data import SESSION_COLUMNS
from src.feature_selection import build_selector
from src.preprocessing import build_preprocessor
from src.segmentation import (
    assign_segment,
    build_kmeans_candidates,
    profile_segments,
    run_segmentation_workflow,
)

_RAW_DATA_EXISTS = repo_path(load_config()["dataset"]["raw_path"]).is_file()


def _base_session() -> dict[str, object]:
    """Load app/example_session.json if available, otherwise return a valid fallback."""
    example_path = repo_path("app/example_session.json")
    if example_path.is_file():
        return json.loads(example_path.read_text(encoding="utf-8"))
    return {
        "Administrative": 2,
        "Administrative_Duration": 45.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 18,
        "ProductRelated_Duration": 620.0,
        "BounceRates": 0.005,
        "ExitRates": 0.02,
        "PageValues": 12.5,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }


def _make_session_fixture(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a small, deterministic session DataFrame for fresh-checkout unit tests."""
    rng = np.random.default_rng(seed)
    template = _base_session()
    months = ["Nov", "May", "Mar", "Dec"]
    visitors = ["Returning_Visitor", "New_Visitor"]

    rows = []
    for i in range(n_rows):
        engaged = i < (n_rows // 2)
        row = dict(template)
        if engaged:
            row["Administrative"] = int(rng.integers(1, 6))
            row["Administrative_Duration"] = float(rng.uniform(20.0, 150.0))
            row["ProductRelated"] = int(rng.integers(15, 45))
            row["ProductRelated_Duration"] = float(rng.uniform(400.0, 1800.0))
            row["BounceRates"] = float(rng.uniform(0.0, 0.02))
            row["ExitRates"] = float(rng.uniform(0.01, 0.04))
            row["PageValues"] = float(rng.uniform(5.0, 35.0))
            row["Revenue"] = True
        else:
            row["Administrative"] = 0
            row["Administrative_Duration"] = 0.0
            row["ProductRelated"] = int(rng.integers(1, 4))
            row["ProductRelated_Duration"] = float(rng.uniform(0.0, 30.0))
            row["BounceRates"] = float(rng.uniform(0.15, 0.20))
            row["ExitRates"] = float(rng.uniform(0.15, 0.20))
            row["PageValues"] = 0.0
            row["Revenue"] = False

        row["Month"] = months[i % len(months)]
        row["VisitorType"] = visitors[i % len(visitors)]
        row["Weekend"] = bool(i % 2 == 0)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df.loc[:, [*SESSION_COLUMNS, "Revenue"]]


class Member5Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.fixture = _make_session_fixture(
            n_rows=40, seed=int(self.config["experiment_seed"])
        )
        self.X_fixture = self.fixture.loc[:, list(SESSION_COLUMNS)]
        self.y_fixture = self.fixture["Revenue"]

    def test_kmeans_candidates_and_assign_segment(self):
        candidates = build_kmeans_candidates(self.config)
        self.assertEqual(list(candidates.keys()), self.config["segmentation"]["candidate_k"])

        # Fit and exercise a test K-Means pipeline every time (no prebuilt artifact required)
        settings = self.config["preprocessing"]
        preprocessor = build_preprocessor(
            scale_numeric=True,
            scaler_type=settings["scaler_type"],
            log_transform_skewed=settings["log_transform_skewed"],
        )
        test_pipeline = Pipeline(
            [
                ("preprocessing", preprocessor),
                (
                    "model",
                    KMeans(
                        n_clusters=2,
                        n_init=5,
                        random_state=int(self.config["experiment_seed"]),
                    ),
                ),
            ]
        )
        test_pipeline.fit(self.X_fixture)

        session = _base_session()
        cluster_id = assign_segment(test_pipeline, session)
        self.assertIsInstance(cluster_id, int)
        self.assertIn(cluster_id, {0, 1})
        self.assertEqual(cluster_id, assign_segment(test_pipeline, session))

        profiles = profile_segments(self.fixture, list(range(len(self.fixture))), test_pipeline)
        self.assertEqual(int(profiles["sessions"].sum()), len(self.fixture))

    def test_feature_selector_reduces_dimensions(self):
        prep = build_preprocessor(scale_numeric=False)
        selector = build_selector(self.config)
        pipe = Pipeline([("prep", prep), ("selector", selector)])

        X_selected = pipe.fit_transform(self.X_fixture, self.y_fixture)
        X_full = prep.transform(self.X_fixture)

        self.assertEqual(X_selected.shape[0], len(self.X_fixture))
        self.assertLessEqual(X_selected.shape[1], X_full.shape[1])
        self.assertGreater(X_selected.shape[1], 0)


@unittest.skipUnless(
    _RAW_DATA_EXISTS,
    "Full UCI dataset not present; skipping full-dataset integration check.",
)
class Member5IntegrationTests(unittest.TestCase):
    def test_full_uci_segmentation_and_example_session(self):
        output = run_segmentation_workflow()
        self.assertEqual(output["chosen_k"], 2)
        self.assertIsNotNone(output["example_verification"])
        self.assertEqual(output["example_verification"]["expected_cluster"], 0)


if __name__ == "__main__":
    unittest.main()