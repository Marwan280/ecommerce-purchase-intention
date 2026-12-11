"""End-to-end checks for the Flask scoring release."""

from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.index import app, example_form_values
import app.scoring as scoring


class FlaskScoringTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_example_scores_with_packaged_models_and_profiles(self):
        purchase = json.loads((scoring.RELEASE_DIR / "purchase_metadata.json").read_text(encoding="utf-8"))
        segments = json.loads((scoring.RELEASE_DIR / "segment_profiles.json").read_text(encoding="utf-8"))
        expected_probability = purchase["app_example"]["probability"]
        expected_cluster = str(segments["example_session_verification"]["expected_cluster"])
        profile = segments["clusters"][expected_cluster]

        self.assertEqual(self.client.get("/?example=1").status_code, 200)
        with self.client.get("/static/site.css") as stylesheet:
            self.assertEqual(stylesheet.status_code, 200)
        response = self.client.post("/", data=example_form_values())
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn(f"{expected_probability:.1%}", page)
        self.assertIn(f"{purchase['threshold']:.2%}", page)
        self.assertIn(escape(profile["display_name"]), page)
        self.assertIn(escape(profile["description"]), page)
        self.assertIn(f"{profile['validation_conversion_rate']:.2%}", page)
        self.assertIn('name="segment-view"', page)
        self.assertIn('name="activity-view"', page)

    def test_invalid_input_is_rejected_before_scoring(self):
        invalid_values = (
            ("BounceRates", "1.1", b"Check bounce rate"),
            ("ProductRelated", "9" * 100, b"Check product pages"),
            ("OperatingSystems", "9" * 100, b"Check operating system code"),
            ("ProductRelated_Duration", "1e308", b"Check product duration"),
        )
        with patch("app.index.open_scoring_model") as load:
            for field, value, message in invalid_values:
                with self.subTest(field=field):
                    data = example_form_values() | {field: value}
                    response = self.client.post("/", data=data)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(message, response.data)
            load.assert_not_called()

    def test_model_failure_keeps_other_prediction_available(self):
        load_model = scoring.open_scoring_model

        def fail_purchase(name, path):
            if name == "probability":
                raise ValueError("Test purchase model failure")
            return load_model(name, path)

        with patch("app.index.open_scoring_model", side_effect=fail_purchase):
            with self.assertLogs(app.logger, level="ERROR"):
                response = self.client.post("/", data=example_form_values())
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Scoring is temporarily unavailable.", response.data)
        self.assertIn(b"Visitor segment comparison", response.data)

    def test_validation_only_without_model_files(self):
        with patch("app.index.scoring_artifact", return_value=scoring.RELEASE_DIR / "missing.joblib"):
            response = self.client.post("/", data=example_form_values())
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Validation mode", response.data)
        self.assertIn(b"browsing activity", response.data)
        self.assertNotIn(b"Visitor segment comparison", response.data)

    def test_mismatched_artifact_is_detected_before_loading(self):
        with TemporaryDirectory() as directory:
            release = Path(directory)
            path = release / "purchase_pipeline.joblib"
            path.write_bytes(b"invalid-pipeline")
            (release / "purchase_metadata.json").write_text(
                json.dumps({"artifact_sha256": "0" * 64, "threshold": 0.25}), encoding="utf-8"
            )
            with patch.object(scoring, "RELEASE_DIR", release), patch.object(scoring, "load_pipeline") as load:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    scoring.open_scoring_model("probability", path)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
