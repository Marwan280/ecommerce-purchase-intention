"""Verify grounded answers and what-if comparisons through Flask."""

import unittest
from unittest.mock import patch

from werkzeug.datastructures import MultiDict

from app.index import SCENARIOS, WHAT_IF_FIELDS, app, example_form_values, parse_session
from app.scoring import RELEASE_DIR, open_scoring_model
from src.bonus.assistant import FALLBACK, answer_question, load_evidence
from src.predict import predict_purchase


class BonusTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_assistant_answers_from_published_results(self):
        examples = (
            ("What is the overall conversion rate?", "dataset", ("1,908", "12,330", "15.47%")),
            ("How many purchases were made in November?", "month", ("November recorded 760", "2,998", "25.35%")),
            ("How many purchases were made in February?", "month", ("February recorded 3", "184", "1.63%")),
            ("Do new or returning visitors buy more often?", "visitor", ("24.91%", "13.93%")),
            ("How does product browsing differ between buyers and non-buyers?", "activity", ("29 product pages", "1,109.91", "16 pages", "510.19")),
            ("Which classifier was selected and how did it perform?", "model", ("Random Forest", "0.7689", "0.3738")),
            ("How many sessions made a purchase in Q4?", "month", ("Q4 recorded 1,091", "5,274", "20.69%", "October, November, December")),
            ("What was the conversion rate in the first quarter?", "month", ("Q1 recorded 195", "2,091", "February, March")),
            ("What was the conversion rate in November?", "month", ("November recorded 760", "25.35%")),
            ("How many purchases during the month of November?", "month", ("November recorded 760",)),
            ("How many sessions resulted in a purchase?", "dataset", ("1,908", "15.47%")),
            ("May I know the overall conversion rate?", "dataset", ("1,908", "15.47%")),
        )
        for question, source_id, expected in examples:
            with self.subTest(question=question):
                response = self.client.post("/assistant", data={"question": question})
                self.assertEqual(response.status_code, 200)
                page = response.get_data(as_text=True)
                for text in expected:
                    self.assertIn(text, page)
                link = f"/assistant/evidence/{source_id}"
                self.assertIn(f'href="{link}"', page)
                with self.client.get(link) as source:
                    self.assertEqual(source.status_code, 200)
                    self.assertEqual(source.mimetype, "text/plain")

    def test_month_evidence_matches_csv_and_overall_purchase_count_stays_unfiltered(self):
        evidence = load_evidence()
        with self.client.get("/assistant/evidence/month") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn("Nov,2998,760,", response.get_data(as_text=True))
            self.assertIn("Feb,184,3,", response.get_data(as_text=True))
        overall = answer_question("How many sessions made a purchase?", evidence)
        self.assertEqual(overall.evidence_ids, ("dataset",))
        self.assertIn("1,908 of 12,330 raw sessions ended in a purchase (15.47%)", overall.text)
        abbreviated = answer_question("How many purchases in Feb?", evidence)
        self.assertEqual(abbreviated.evidence_ids, ("month",))
        self.assertIn("February recorded 3 purchases", abbreviated.text)
        without_months = {key: value for key, value in evidence.items() if value.source != "month"}
        self.assertEqual(answer_question("How many purchases in November?", without_months), FALLBACK)

    def test_assistant_declines_unsupported_and_missing_evidence(self):
        evidence = load_evidence()
        for question in (
            "What was the weather in November?",
            "How many purchases in January?",
            "How many purchases in November 2020?",
            "How many sessions made a purchase in 2020?",
            "How many purchases in Q4 2020?",
            "How many purchases were recorded last quarter?",
            "How many purchases in Q5?",
            "How many purchases in Q4 by returning visitors?",
            "How many sessions made a purchase on weekends?",
            "How many weekday sessions made a purchase?",
            "How many mobile sessions made a purchase?",
            "How many purchases in November and February?",
            "How many purchases did returning visitors make in February?",
            "How many purchases were made in November by returning visitors?",
            "How much revenue in dollars did new visitors generate?",
            "How many cars were sold in the dataset?",
            "How many sessions made a purchase after using a coupon?",
        ):
            with self.subTest(question=question):
                self.assertEqual(answer_question(question, evidence), FALLBACK)
        with patch("app.index.load_evidence", return_value={}):
            page = self.client.post("/assistant", data={"question": "What is the overall conversion rate?"})
            self.assertEqual(page.status_code, 200)
            self.assertNotIn(b'href="/assistant/evidence/', page.data)
            self.assertIn(b"enough project evidence", page.data)
        for question in ("How many sessions made a purchase in 2020?", "How many purchases in Q4 2020?"):
            with self.subTest(question=question):
                response = self.client.post("/assistant", data={"question": question})
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"enough project evidence", response.data)
                self.assertNotIn(b"1,908", response.data)
        self.assertEqual(self.client.get("/assistant/evidence/unknown").status_code, 404)
        self.assertEqual(self.client.post("/assistant", data={"question": ""}).status_code, 400)

    def test_all_three_presets_match_released_classifier(self):
        baseline = example_form_values()
        pipeline, _ = open_scoring_model("probability", RELEASE_DIR / "purchase_pipeline.joblib")
        original = predict_purchase(pipeline, parse_session(MultiDict(baseline)))
        self.assertAlmostEqual(original, 0.06464039702226596)
        expected_changes = {"product-browsing": 3.35, "lower-exits": 9.01, "new-visitor": 5.09}
        for name, (_, edits) in SCENARIOS.items():
            with self.subTest(scenario=name):
                self.assertEqual(self.client.get(f"/what-if?scenario={name}").status_code, 200)
                modified = predict_purchase(pipeline, parse_session(MultiDict(baseline | edits)))
                self.assertAlmostEqual((modified - original) * 100, expected_changes[name], places=2)
                comparison = self.client.post("/what-if", data=self._comparison(baseline, edits))
                self.assertEqual(comparison.status_code, 200)
                page = comparison.get_data(as_text=True)
                self.assertIn(f"{original:.2%}", page)
                self.assertIn(f"{modified:.2%}", page)
                self.assertIn(f"{(modified-original)*100:+.2f} percentage points", page)
                self.assertIn("does not establish a causal effect", page)

    def test_comparison_supports_a_custom_original_negative_delta_and_no_change(self):
        baseline = example_form_values() | SCENARIOS["new-visitor"][1]
        form = self.client.post("/what-if", data=baseline)
        self.assertEqual(form.status_code, 200)
        self.assertIn(b'name="original.VisitorType" value="New_Visitor"', form.data)
        no_change = self.client.post("/what-if", data=self._comparison(baseline, {}))
        self.assertIn(b"No change in the model estimate", no_change.data)
        revert = self.client.post(
            "/what-if", data=self._comparison(baseline, {"VisitorType": "Returning_Visitor"}),
        )
        self.assertIn(b"-5.09 percentage points", revert.data)

    def test_invalid_or_missing_inputs_are_rejected_before_loading_the_model(self):
        baseline = example_form_values()
        duplicate = MultiDict(self._comparison(baseline, {}))
        duplicate.add("ProductRelated", "55")
        missing_field = self._comparison(baseline, {})
        del missing_field["BounceRates"]
        payloads = (
            self._comparison(baseline, {"ExitRates": "1.2"}),
            self._comparison(baseline, {"Revenue": "true"}),
            self._comparison(baseline | {"Month": "invalid"}, {}),
            duplicate,
            missing_field,
        )
        with patch("app.index.open_scoring_model") as load_model:
            for payload in payloads:
                with self.subTest(payload=payload):
                    self.assertEqual(self.client.post("/what-if", data=payload).status_code, 400)
            load_model.assert_not_called()

    def test_missing_purchase_model_disables_comparison(self):
        baseline = example_form_values()
        with patch("app.index.scoring_artifact", return_value=RELEASE_DIR / "missing.joblib"):
            page = self.client.get("/what-if")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"fitted purchase model is currently unavailable", page.data)
            attempted = self.client.post("/what-if", data=self._comparison(baseline, {}))
            self.assertEqual(attempted.status_code, 503)

    @staticmethod
    def _comparison(baseline, edits):
        return {f"original.{name}": value for name, value in baseline.items()} | {
            name: baseline[name] for name in WHAT_IF_FIELDS
        } | edits
