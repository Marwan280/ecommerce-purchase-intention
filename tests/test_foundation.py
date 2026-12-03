import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from app.index import app as web_app
from src.baseline import build_baseline
from src.classification import build_tree_models
from src.config import ROOT, load_config, repo_path
from src.data import SESSION_COLUMNS, load_sessions, session_frame
from src.predict import load_pipeline, predict_purchase
from src.preprocessing import split_indices
from src.segmentation import assign_segment, build_kmeans_candidates


SESSION = {
    "Administrative": 1,
    "Administrative_Duration": 10.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 4,
    "ProductRelated_Duration": 80.0,
    "BounceRates": 0.05,
    "ExitRates": 0.1,
    "SpecialDay": 0.0,
    "Month": "June",
    "OperatingSystems": 2,
    "Browser": 1,
    "Region": 1,
    "TrafficType": 1,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def fit_test_pipelines(config):
    sessions = pd.concat(
        [session_frame(dict(SESSION, ProductRelated=value)) for value in (0, 1, 8, 10)],
        ignore_index=True,
    )

    def input_transform():
        return ColumnTransformer([("count", "passthrough", ["ProductRelated"])])

    purchase = Pipeline([("input", input_transform()), ("model", build_baseline(config))])
    segmenter = Pipeline([("input", input_transform()), ("model", build_kmeans_candidates(config)[2])])
    return purchase.fit(sessions, [False, False, True, True]), segmenter.fit(sessions)


class FoundationTests(unittest.TestCase):
    def test_config_override_preserves_the_split_and_other_settings(self):
        base = load_config()
        copy = load_config("configs/forest_example.yaml")
        self.assertEqual(copy["experiment_seed"], 17)
        self.assertEqual(copy["models"]["random_forest"]["n_estimators"], 200)
        self.assertEqual(base["models"]["random_forest"]["n_estimators"], 100)

        copy["experiment_seed"] = base["experiment_seed"]
        copy["models"]["random_forest"]["n_estimators"] = 100
        self.assertEqual(copy, base)

    def test_unknown_settings_and_fixed_split_overrides_are_rejected(self):
        for overrides in ({"split": {"seed": 0}}, {"models": {"random_forest": {"typo": 10}}}):
            with self.subTest(overrides=overrides), patch(
                "src.config._read_yaml", side_effect=[load_config(), overrides]
            ):
                with self.assertRaises(ValueError):
                    load_config("configs/forest_example.yaml")

    def test_paths_are_rooted_in_the_checkout(self):
        self.assertEqual(repo_path("data/README.md"), ROOT / "data" / "README.md")
        for path in ("../other.csv", ROOT / "README.md"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                repo_path(path)

    def test_raw_csv_reader_preserves_row_ids_and_checks_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sessions.csv"
            config = load_config()
            raw = pd.DataFrame([dict(SESSION, Revenue=True, PageValues=0.0)])
            raw.to_csv(path, index=False)
            with patch("src.data.repo_path", return_value=path):
                loaded = load_sessions(config)
                self.assertEqual(loaded.index.name, "source_row")
                self.assertEqual(list(loaded.index), [0])
                self.assertTrue(loaded.loc[0, "Revenue"])
                raw.assign(Revenue="unknown").to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "Boolean"):
                    load_sessions(config)

    def test_split_is_disjoint_stratified_and_independent_of_experiment_seed(self):
        sessions = pd.DataFrame({"Revenue": [True] * 20 + [False] * 80}, index=range(101, 201))
        base = split_indices(sessions, load_config())
        override = split_indices(sessions, load_config("configs/forest_example.yaml"))
        self.assertEqual([len(rows) for rows in base.values()], [60, 20, 20])
        self.assertEqual(sum(map(len, base.values())), len(set().union(*base.values())))
        for name, rows in base.items():
            self.assertTrue(rows.equals(override[name]))
            self.assertAlmostEqual(sessions.loc[rows, "Revenue"].mean(), 0.2)

    def test_estimator_factories_use_the_experiment_settings(self):
        config = load_config("configs/forest_example.yaml")
        self.assertEqual(build_baseline(config).random_state, 17)
        models = build_tree_models(config)
        self.assertEqual(models["random_forest"].n_estimators, 200)
        self.assertEqual(models["decision_tree"].random_state, 17)
        self.assertEqual(list(build_kmeans_candidates(config)), config["segmentation"]["candidate_k"])

    def test_session_validation_and_order(self):
        reversed_session = dict(reversed(list(SESSION.items())))
        self.assertEqual(tuple(session_frame(reversed_session).columns), SESSION_COLUMNS)
        for change in (
            {"Revenue": True}, {"PageValues": 1.0}, {"ExitRates": 1.1}, {"Month": "Jun"},
            {"Weekend": 1}, {"ProductRelated": True}, {"ProductRelated_Duration": float("nan")},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                session_frame(SESSION | change)

    def test_inference_matches_held_pipelines_and_rejects_a_mismatched_schema(self):
        config = load_config()
        purchase, segmenter = fit_test_pipelines(config)
        frame = session_frame(SESSION)
        positive = list(purchase.classes_).index(True)
        self.assertEqual(predict_purchase(purchase, SESSION), purchase.predict_proba(frame)[0, positive])
        self.assertEqual(assign_segment(segmenter, SESSION), segmenter.predict(frame)[0])

        wrong = Pipeline([("model", build_baseline(config))])
        wrong.fit(pd.DataFrame({"Wrong": [1, 2]}), [False, True])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            joblib.dump(wrong, path)
            with self.assertRaisesRegex(ValueError, "input columns"):
                load_pipeline(path)

    def test_app_validates_sessions_while_artifacts_are_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("app.index.repo_path", side_effect=lambda path: Path(directory) / Path(path).name):
                client = web_app.test_client()
                page = client.get("/")
                self.assertEqual(page.status_code, 200)
                self.assertIn(b"Validate session", page.data)
                with client.get("/static/site.css") as stylesheet:
                    self.assertEqual(stylesheet.status_code, 200)

                payload = dict(SESSION, Weekend="false")
                valid = client.post("/", data=payload)
                self.assertEqual(valid.status_code, 200)
                self.assertIn(b"Session inputs are valid", valid.data)
                self.assertIn(b'class="metric-pending"', valid.data)
                self.assertNotIn(b"Project 6", valid.data)
                self.assertNotIn(b"AIE323", valid.data)

                for overrides in ({"ExitRates": "1.1"}, {"ProductRelated": "2.5"}, {"Weekend": "maybe"}):
                    with self.subTest(overrides=overrides):
                        invalid = client.post("/", data=payload | overrides)
                        self.assertEqual(invalid.status_code, 400)
                        self.assertIn(b'role="alert"', invalid.data)

    def test_app_scores_with_fitted_pipelines(self):
        config = load_config()
        purchase, segmenter = fit_test_pipelines(config)
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                name: Path(directory) / Path(name).name
                for name in config["artifacts"].values()
            }
            joblib.dump(purchase, paths[config["artifacts"]["purchase_pipeline"]])
            joblib.dump(segmenter, paths[config["artifacts"]["segment_pipeline"]])
            with patch("app.index.repo_path", side_effect=paths.__getitem__):
                response = web_app.test_client().post("/", data=dict(SESSION, Weekend="false"))
                self.assertEqual(response.status_code, 200)
                self.assertIn(f"<dd>{predict_purchase(purchase, SESSION):.1%}</dd>".encode(), response.data)
                self.assertIn(f"<dd>{assign_segment(segmenter, SESSION)}</dd>".encode(), response.data)


if __name__ == "__main__":
    unittest.main()
