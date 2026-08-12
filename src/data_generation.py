"""
data_generation.py
-------------------
Generates a synthetic consumer credit-risk dataset for demonstrating an
end-to-end MLOps pipeline (training, evaluation, drift monitoring, serving).

No real customer data is used anywhere in this project. Feature
relationships are hand-designed to mimic realistic credit risk drivers
(utilization, DTI, delinquency history, income) so that the trained model
produces sensible, explainable behavior.

Usage:
    python -m src.data_generation --n-rows 15000 --out data/credit_risk.csv
    python -m src.data_generation --n-rows 3000 --out data/production_sample.csv --drift
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42

HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN", "OTHER"]
LOAN_PURPOSE = [
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "major_purchase",
    "medical",
    "small_business",
    "other",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_credit_risk_data(
    n_rows: int = 15000,
    seed: int = RANDOM_SEED,
    drift: bool = False,
) -> pd.DataFrame:
    """Generate a synthetic credit-risk dataset.

    Parameters
    ----------
    n_rows: number of applicants to simulate.
    seed: RNG seed for reproducibility.
    drift: if True, shifts several feature distributions to simulate a
        "production" population that has drifted away from the training
        population (used by src/monitor_drift.py to demonstrate PSI-based
        drift detection).
    """
    rng = np.random.default_rng(seed)

    # --- Base demographic / financial features -----------------------------
    age = np.clip(rng.normal(41 if not drift else 34, 11, n_rows), 18, 80).round(0)

    income_mean = 62000 if not drift else 51000
    annual_income = np.clip(rng.lognormal(mean=np.log(income_mean), sigma=0.45, size=n_rows), 15000, 400000)

    employment_length = np.clip(rng.normal(6.5, 4.5, n_rows), 0, 40).round(1)

    credit_score = np.clip(rng.normal(690 if not drift else 660, 55, n_rows), 300, 850).round(0)

    credit_utilization = np.clip(rng.beta(2.2 if not drift else 3.0, 4.0, n_rows), 0.0, 1.0)

    num_credit_lines = np.clip(rng.poisson(8, n_rows), 0, 35)

    num_late_payments_2yr = np.clip(
        rng.poisson(0.35 if not drift else 0.9, n_rows), 0, 15
    )

    debt_to_income = np.clip(rng.normal(0.32 if not drift else 0.42, 0.14, n_rows), 0.0, 1.5)

    loan_amount = np.clip(rng.lognormal(mean=np.log(12000), sigma=0.55, size=n_rows), 1000, 60000)

    loan_term_months = rng.choice([36, 60], size=n_rows, p=[0.65, 0.35])

    previous_defaults = rng.choice(
        [0, 1, 2], size=n_rows, p=[0.86, 0.11, 0.03] if not drift else [0.74, 0.20, 0.06]
    )

    home_ownership = rng.choice(HOME_OWNERSHIP, size=n_rows, p=[0.42, 0.40, 0.14, 0.04])
    loan_purpose = rng.choice(
        LOAN_PURPOSE, size=n_rows, p=[0.28, 0.22, 0.13, 0.12, 0.10, 0.08, 0.07]
    )

    inquiries_6mo = np.clip(rng.poisson(1.1, n_rows), 0, 12)

    # --- Latent default probability (ground-truth generating process) ------
    # Standardize key drivers so coefficients are interpretable.
    z_credit_score = (credit_score - 690) / 55
    z_dti = (debt_to_income - 0.32) / 0.14
    z_util = (credit_utilization - 0.4) / 0.2
    z_income = (np.log(annual_income) - np.log(62000)) / 0.45

    logit = (
        -1.35
        - 1.55 * z_credit_score
        + 1.10 * z_dti
        + 0.95 * z_util
        - 0.30 * z_income
        + 0.55 * num_late_payments_2yr
        + 0.85 * previous_defaults
        + 0.10 * inquiries_6mo
        - 0.05 * employment_length
        + rng.normal(0, 0.55, n_rows)  # irreducible noise
    )
    default_prob = _sigmoid(logit)
    defaulted = rng.binomial(1, default_prob)

    df = pd.DataFrame(
        {
            "applicant_id": [f"APP{100000 + i}" for i in range(n_rows)],
            "age": age.astype(int),
            "annual_income": annual_income.round(2),
            "employment_length_years": employment_length,
            "credit_score": credit_score.astype(int),
            "credit_utilization": credit_utilization.round(3),
            "num_credit_lines": num_credit_lines.astype(int),
            "num_late_payments_2yr": num_late_payments_2yr.astype(int),
            "debt_to_income": debt_to_income.round(3),
            "loan_amount": loan_amount.round(2),
            "loan_term_months": loan_term_months.astype(int),
            "previous_defaults": previous_defaults.astype(int),
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "inquiries_last_6mo": inquiries_6mo.astype(int),
            "defaulted": defaulted.astype(int),
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic credit-risk data.")
    parser.add_argument("--n-rows", type=int, default=15000)
    parser.add_argument("--out", type=str, default="data/credit_risk.csv")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Generate a distribution-shifted sample (simulated production drift).",
    )
    args = parser.parse_args()

    df = generate_credit_risk_data(n_rows=args.n_rows, seed=args.seed, drift=args.drift)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path} (default rate: {df['defaulted'].mean():.2%})")


if __name__ == "__main__":
    main()
