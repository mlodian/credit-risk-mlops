"""
Tests for the Flask serving API. Requires a trained model to already
exist at models/model.joblib (run `python -m src.train` first, or use
scripts/run_pipeline.sh which does this automatically before tests).
"""

import unittest

from src import config


VALID_APPLICANT = {
    "age": 34,
    "annual_income": 58000,
    "employment_length_years": 4.5,
    "credit_score": 690,
    "credit_utilization": 0.35,
    "num_credit_lines": 6,
    "num_late_payments_2yr": 0,
    "debt_to_income": 0.28,
    "loan_amount": 12000,
    "loan_term_months": 36,
    "previous_defaults": 0,
    "home_ownership": "RENT",
    "loan_purpose": "debt_consolidation",
    "inquiries_last_6mo": 1,
}


@unittest.skipUnless(config.MODEL_PATH.exists(), "Trained model not found; run `python -m src.train` first.")
class TestPredictAPI(unittest.TestCase):
    def setUp(self):
        from api.app import app

        self.client = app.test_client()

    def test_health_ok(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["model_loaded"])

    def test_predict_valid_applicant(self):
        resp = self.client.post("/predict", json=VALID_APPLICANT)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("default_probability", body)
        self.assertIn("risk_tier", body)
        self.assertGreaterEqual(body["default_probability"], 0.0)
        self.assertLessEqual(body["default_probability"], 1.0)
        self.assertIn(body["risk_tier"], {"LOW", "MEDIUM", "HIGH"})

    def test_predict_missing_field_returns_422(self):
        bad_payload = dict(VALID_APPLICANT)
        del bad_payload["credit_score"]
        resp = self.client.post("/predict", json=bad_payload)
        self.assertEqual(resp.status_code, 422)
        self.assertIn("credit_score", resp.get_json()["missing_fields"])

    def test_predict_non_json_returns_400(self):
        resp = self.client.post("/predict", data="not json", content_type="text/plain")
        self.assertEqual(resp.status_code, 400)

    def test_higher_risk_profile_scores_higher(self):
        risky_applicant = dict(VALID_APPLICANT)
        risky_applicant.update(
            {
                "credit_score": 560,
                "debt_to_income": 0.75,
                "credit_utilization": 0.95,
                "num_late_payments_2yr": 4,
                "previous_defaults": 2,
            }
        )
        safe_resp = self.client.post("/predict", json=VALID_APPLICANT).get_json()
        risky_resp = self.client.post("/predict", json=risky_applicant).get_json()
        self.assertGreater(risky_resp["default_probability"], safe_resp["default_probability"])

    def test_model_metadata_endpoint(self):
        resp = self.client.get("/model/metadata")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("model_version", resp.get_json())


if __name__ == "__main__":
    unittest.main()
