import unittest

import pandas as pd

from src.features import add_engineered_features, build_preprocessor, get_feature_columns


class TestFeatureEngineering(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame(
            {
                "age": [30, 45],
                "annual_income": [50000, 100000],
                "employment_length_years": [3.0, 10.0],
                "credit_score": [680, 740],
                "credit_utilization": [0.4, 0.1],
                "num_credit_lines": [5, 12],
                "num_late_payments_2yr": [1, 0],
                "debt_to_income": [0.3, 0.2],
                "loan_amount": [10000, 20000],
                "loan_term_months": [36, 60],
                "previous_defaults": [0, 0],
                "home_ownership": ["RENT", "OWN"],
                "loan_purpose": ["debt_consolidation", "home_improvement"],
                "inquiries_last_6mo": [1, 0],
            }
        )

    def test_engineered_columns_added(self):
        result = add_engineered_features(self.sample)
        for col in ["loan_to_income", "delinquency_score", "thin_file_flag"]:
            self.assertIn(col, result.columns)

    def test_loan_to_income_calculation(self):
        result = add_engineered_features(self.sample)
        self.assertAlmostEqual(result.loc[0, "loan_to_income"], 10000 / 50000, places=4)

    def test_thin_file_flag(self):
        result = add_engineered_features(self.sample)
        # first row has 5 credit lines (>= 3) -> not thin file
        self.assertEqual(result.loc[0, "thin_file_flag"], 0)

    def test_preprocessor_fits_and_transforms(self):
        engineered = add_engineered_features(self.sample)
        X = engineered[get_feature_columns()]
        preprocessor = build_preprocessor()
        X_t = preprocessor.fit_transform(X)
        self.assertEqual(X_t.shape[0], 2)
        self.assertGreater(X_t.shape[1], len(get_feature_columns()))  # one-hot expands columns

    def test_no_missing_values_after_engineering(self):
        result = add_engineered_features(self.sample)
        self.assertFalse(result[get_feature_columns()].isnull().any().any())


if __name__ == "__main__":
    unittest.main()
