"""
predict.py
----------
Shared inference logic used by both the CLI and the Flask serving API.
Loading model + preprocessor once and reusing them avoids the classic
"reload model on every request" latency mistake.

CLI usage:
    python -m src.predict --input '{"age": 35, "annual_income": 62000, ...}'
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from src import config
from src.features import prepare_features


class CreditRiskModel:
    """Thin wrapper bundling the fitted preprocessor + estimator + metadata."""

    def __init__(self) -> None:
        if not config.MODEL_PATH.exists() or not config.PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Train the model first with: python -m src.train"
            )
        self.model = joblib.load(config.MODEL_PATH)
        self.preprocessor = joblib.load(config.PREPROCESSOR_PATH)
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)

    def predict_one(self, applicant: dict) -> dict:
        df = pd.DataFrame([applicant])
        missing = set(config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required fields: {sorted(missing)}")

        X = prepare_features(df)
        X_t = self.preprocessor.transform(X)
        proba = float(self.model.predict_proba(X_t)[0, 1])

        if proba < 0.10:
            risk_tier = "LOW"
        elif proba < 0.30:
            risk_tier = "MEDIUM"
        else:
            risk_tier = "HIGH"

        return {
            "default_probability": round(proba, 4),
            "risk_tier": risk_tier,
            "model_version": self.metadata["model_version"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a single applicant from the CLI.")
    parser.add_argument("--input", type=str, required=True, help="JSON string of applicant features.")
    args = parser.parse_args()

    applicant = json.loads(args.input)
    model = CreditRiskModel()
    result = model.predict_one(applicant)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
