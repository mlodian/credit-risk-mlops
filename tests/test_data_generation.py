import unittest

from src.config import ALL_FEATURES, TARGET
from src.data_generation import generate_credit_risk_data


class TestDataGeneration(unittest.TestCase):
    def test_row_count(self):
        df = generate_credit_risk_data(n_rows=500, seed=1)
        self.assertEqual(len(df), 500)

    def test_required_columns_present(self):
        df = generate_credit_risk_data(n_rows=100, seed=1)
        for col in ALL_FEATURES + [TARGET]:
            self.assertIn(col, df.columns)

    def test_target_is_binary(self):
        df = generate_credit_risk_data(n_rows=500, seed=1)
        self.assertTrue(set(df[TARGET].unique()).issubset({0, 1}))

    def test_reasonable_default_rate(self):
        # Sanity check: default rate should be plausible for a consumer
        # credit portfolio, not degenerate (all-0 or all-1).
        df = generate_credit_risk_data(n_rows=5000, seed=1)
        rate = df[TARGET].mean()
        self.assertGreater(rate, 0.02)
        self.assertLess(rate, 0.40)

    def test_reproducible_with_same_seed(self):
        df1 = generate_credit_risk_data(n_rows=200, seed=7)
        df2 = generate_credit_risk_data(n_rows=200, seed=7)
        self.assertTrue(df1.equals(df2))

    def test_drift_shifts_distribution(self):
        baseline = generate_credit_risk_data(n_rows=5000, seed=1, drift=False)
        drifted = generate_credit_risk_data(n_rows=5000, seed=1, drift=True)
        # Drifted sample should show a materially lower average credit score.
        self.assertLess(drifted["credit_score"].mean(), baseline["credit_score"].mean() - 10)


if __name__ == "__main__":
    unittest.main()
