import unittest

import numpy as np

from src.evaluate import evaluate_predictions
from src.run_member4_classification import _best_f1_threshold


class ClassificationTests(unittest.TestCase):
    def test_metrics_use_explicit_threshold_and_normalize_binary_labels(self):
        metrics = evaluate_predictions(
            ["false", "true", 0, 1], [0.2, 0.4, 0.9, 0.8], threshold=0.6,
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)

    def test_invalid_labels_scores_and_threshold_are_rejected(self):
        for labels, scores, threshold in (
            ([False, "unknown"], [0.2, 0.8], 0.5),
            ([False, False], [0.2, 0.8], 0.5),
            ([False, True], [0.2, np.nan], 0.5),
            ([False, True], [0.2, 1.1], 0.5),
            ([False, True], [0.2], 0.5),
            ([False, True], [0.2, 0.8], -0.1),
        ):
            with self.subTest(labels=labels, scores=scores, threshold=threshold):
                with self.assertRaises(ValueError):
                    evaluate_predictions(labels, scores, threshold=threshold)

    def test_threshold_matches_exhaustive_validation_search_with_ties(self):
        labels = [True, False, False, True]
        scores = [0.9, 0.8, 0.7, 0.6]
        cutoffs = []
        for cutoff in sorted({0.0, 1.0, *scores}):
            metrics = evaluate_predictions(labels, scores, threshold=cutoff)
            cutoffs.append((metrics["f1"], metrics["precision"], cutoff))
        expected = max(cutoffs)[2]
        self.assertEqual(expected, 0.9)
        self.assertEqual(_best_f1_threshold(labels, scores), expected)
