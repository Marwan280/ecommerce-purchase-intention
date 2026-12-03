import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.config import load_config
from src.data import SESSION_COLUMNS, load_sessions, normalize_target_values
from src.preprocessing import (
    ENGINEERED, OFFLINE_COLUMNS, SessionFeatureEngineer, build_preprocessor,
    fit_and_package_artifacts, load_and_clean_data, split_indices, transform_new_inputs,
)


def session(**overrides):
    return dict(zip(SESSION_COLUMNS, (
        1, 10.0, 1, 20.0, 3, 70.0, 0.05, 0.1, 0.0,
        "June", 2, 1, 1, 1, "Returning_Visitor", False,
    ))) | overrides


class PreprocessingTests(unittest.TestCase):
    def test_required_columns_and_repeated_headers(self):
        frame = pd.DataFrame([session()])
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            SessionFeatureEngineer(include_page_values=True).fit(frame)
        with self.assertRaisesRegex(ValueError, "Duplicate column names"):
            SessionFeatureEngineer().transform(pd.concat([frame, frame[["Month"]]], axis=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sessions.csv"
            raw = frame.assign(PageValues=0, Revenue=False)
            pd.concat([raw, raw[["Month"]]], axis=1).to_csv(path, index=False)
            with patch("src.data.repo_path", return_value=path):
                with self.assertRaisesRegex(ValueError, "Duplicate column names"):
                    load_sessions(load_config())

    def test_target_values(self):
        values = pd.Series([" False ", 1, True, "0.0"], index=[1, 3, 5, 7], name="Revenue")
        expected = pd.Series([False, True, True, False], index=values.index, name="Revenue")
        pd.testing.assert_series_equal(normalize_target_values(values), expected)
        for value in ("unknown", 2, "01", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Boolean"):
                normalize_target_values(pd.Series([True, value], name="Revenue"))

    def test_eight_offline_features_and_division_by_zero(self):
        rows = pd.DataFrame([
            session(PageValues=9, Revenue=True),
            session(Administrative=0, Informational=0, ProductRelated=0, Administrative_Duration=0,
                    Informational_Duration=0, ProductRelated_Duration=0, ExitRates=0, PageValues=-1),
        ])
        engineer = SessionFeatureEngineer(include_page_values=True, log_transform_skewed=False)
        features = engineer.fit_transform(rows)
        np.testing.assert_allclose(features.loc[0, list(ENGINEERED)].astype(float), [5, 100, 20, .6, .7, .5, 1, 1])
        self.assertTrue(features.loc[1, list(ENGINEERED[2:7])].isna().all())
        self.assertNotIn("Revenue", features)
        self.assertEqual(tuple(features), tuple(engineer.get_feature_names_out()))
        logged = SessionFeatureEngineer(include_page_values=True).transform(rows)
        self.assertAlmostEqual(logged.loc[0, "TotalPages"], np.log1p(5))

    def test_invalid_values_and_unknown_categories(self):
        train = pd.DataFrame([session(), session(Month=None, Browser=None, VisitorType=" ", Weekend="bad")])
        holdout = pd.DataFrame([
            session(Month="Jan", Browser=999, VisitorType="Unseen"),
            session(Month=None, Browser=1.25, VisitorType=" ", Weekend="bad",
                    ProductRelated=-1, ExitRates=2, Administrative_Duration=np.inf),
        ])
        features = SessionFeatureEngineer().transform(holdout)
        self.assertTrue(features.loc[1, [
            "Month", "Browser", "VisitorType", "Weekend", "ProductRelated",
            "ExitRates", "Administrative_Duration", "TotalPages", "IsReturningVisitor",
        ]].isna().all())
        preprocessor = build_preprocessor(scale_numeric=False)
        self.assertIsInstance(preprocessor, ColumnTransformer)
        self.assertFalse(hasattr(preprocessor, "transformers_"))
        self.assertEqual(preprocessor.fit_transform(train).shape, (2, 26))
        names = preprocessor.get_feature_names_out().tolist()
        self.assertNotIn("PageValues", names)
        self.assertNotIn("HasPageValue", names)
        self.assertFalse(any(name.endswith("_nan") for name in names))
        transformed = preprocessor.transform(holdout)
        for category in ("Month", "Browser", "VisitorType"):
            columns = [index for index, name in enumerate(names) if name.startswith(category + "_")]
            np.testing.assert_array_equal(transformed[0, columns], 0)
            self.assertEqual(transformed[1, columns].sum(), 1)
        self.assertTrue(np.isfinite(transformed).all())

    def test_validation_and_test_reuse_training_statistics_and_order(self):
        train = pd.DataFrame([session(Administrative=1, ExitRates=None),
                              session(Administrative=3, ExitRates=None)])
        validation = pd.DataFrame([session(Administrative=None, Month="Feb", ExitRates=.3)])
        test = pd.DataFrame([session(Administrative=100, Month="Sep", ExitRates=.6)])
        for scaler in ("robust", "standard"):
            with self.subTest(scaler=scaler):
                pre = build_preprocessor(scale_numeric=True, scaler_type=scaler, log_transform_skewed=False)
                matrix = pre.fit_transform(train)
                names = pre.get_feature_names_out().tolist()
                self.assertNotIn("Month_Feb", names)
                self.assertNotIn("Month_Sep", names)
                admin = names.index("Administrative")
                np.testing.assert_allclose(matrix[:, admin], [-1, 1])
                self.assertEqual(pre.transform(validation)[0, admin], 0)
                for frame in (validation, test):
                    result = pre.transform(frame)
                    self.assertEqual(result.shape, (1, len(names)))
                    self.assertTrue(np.isfinite(result).all())
                    np.testing.assert_array_equal(pre.transform(frame[frame.columns[::-1]]), result)

    def test_archive_style_export_and_inference_round_trip(self):
        records = [session(Administrative=i, PageValues=0, Revenue=i % 2) for i in range(40)]
        records.extend([records[0], session(
            Administrative=10000, PageValues=-1, Revenue="TRUE", Month=" ",
            ProductRelated="invalid", Browser=-1, ExitRates=np.inf,
        )])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sessions.csv"
            pd.DataFrame(records).to_csv(path, index=False)
            config = load_config()
            output = root / "processed"
            with patch("src.data.repo_path", return_value=path), patch("src.preprocessing.repo_path", return_value=path):
                cleaned = load_and_clean_data(config)
                fit_and_package_artifacts(config, output_dir=output)
            self.assertNotIn(40, cleaned.index)
            self.assertEqual(cleaned.loc[41, "Administrative"], 10000)
            audit = json.loads((output / "data_quality_report.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["exact_duplicate_rows"], 1)
            self.assertEqual(audit["missing_values_by_column"]["Month"], 1)
            self.assertEqual(audit["numeric_conversion_failures"]["ProductRelated"], 1)
            self.assertEqual(audit["domain_violations"]["ExitRates:nonfinite"], 1)
            self.assertEqual(audit["iqr_outlier_candidates"]["Administrative"]["upper_outliers"], 1)
            manifest = json.loads((output / "splits.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["random_seed"], 42)
            self.assertEqual(manifest["split_ratios"], [.70, .15, .15])
            self.assertEqual(len(manifest["raw_sha256"]), 64)
            bundle = output / "preprocessing_bundle.joblib"
            matrix, names = transform_new_inputs({"Month": "Jan", "Browser": 999}, bundle)
            self.assertTrue(np.isfinite(matrix).all())
            self.assertEqual(matrix.shape, (1, len(names)))
            self.assertIn("HasPageValue", names)
            with self.assertRaisesRegex(ValueError, "Unexpected input columns"):
                transform_new_inputs({"Revenue": True}, bundle)
            split = split_indices(cleaned, config)
            with np.load(output / "processed_splits.npz") as data:
                self.assertEqual(data["feature_names"].tolist(), names)
                for name, suffix in (("train", "train"), ("validation", "val"), ("test", "test")):
                    rows = split[name]
                    self.assertEqual(manifest[f"{suffix}_row_ids"], rows.tolist())
                    restored, _ = transform_new_inputs(cleaned.loc[rows, list(OFFLINE_COLUMNS)], bundle)
                    np.testing.assert_array_equal(restored, data[f"X_{suffix}"])
                    np.testing.assert_array_equal(cleaned.loc[rows, "Revenue"], data[f"y_{suffix}"])
