"""Unit tests for Member 5 segmentation and feature selection."""

import json
import unittest

from src.config import load_config, repo_path
from src.data import SESSION_COLUMNS
from src.feature_selection import build_selector
from src.predict import load_pipeline
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices
from src.segmentation import assign_segment, build_kmeans_candidates
from sklearn.pipeline import Pipeline


class Member5Tests(unittest.TestCase):
    def test_kmeans_candidates_and_assign_segment(self):
        config = load_config()
        candidates = build_kmeans_candidates(config)
        self.assertEqual(list(candidates.keys()), config["segmentation"]["candidate_k"])

        artifact_path = repo_path(config["artifacts"]["segment_pipeline"])
        if artifact_path.is_file():
            pipeline = load_pipeline(artifact_path)
            example_path = repo_path("app/example_session.json")
            session = json.loads(example_path.read_text(encoding="utf-8"))
            cluster_id = assign_segment(pipeline, session)
            self.assertIsInstance(cluster_id, int)
            self.assertGreaterEqual(cluster_id, 0)

    def test_feature_selector_reduces_dimensions(self):
        config = load_config()
        sessions = load_and_clean_data(config)
        rows = split_indices(sessions, config)
        X_train = sessions.loc[rows["train"][:300], list(SESSION_COLUMNS)]
        y_train = sessions.loc[rows["train"][:300], config["dataset"]["target"]]

        prep = build_preprocessor(scale_numeric=False)
        selector = build_selector(config)
        pipe = Pipeline([("prep", prep), ("selector", selector)])
        X_selected = pipe.fit_transform(X_train, y_train)
        X_full = prep.transform(X_train)

        self.assertLessEqual(X_selected.shape[1], X_full.shape[1])
        self.assertGreater(X_selected.shape[1], 0)


if __name__ == "__main__":
    unittest.main()