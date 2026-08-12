"""
features.py
------------
Feature engineering and preprocessing pipeline shared by training,
evaluation, drift monitoring, and online inference. Keeping a single
`build_preprocessor()` used everywhere prevents train/serve skew.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a small number of interpretable, higher-signal features.

    Applied identically at train time and inference time so the model
    never sees a feature distribution it wasn't trained on.
    """
    df = df.copy()

    # Loan amount relative to annual income - a classic affordability signal.
    df["loan_to_income"] = (df["loan_amount"] / df["annual_income"].clip(lower=1)).round(4)

    # Composite delinquency signal: late payments + prior defaults.
    df["delinquency_score"] = df["num_late_payments_2yr"] + 2 * df["previous_defaults"]

    # Credit "thinness": very few lines can be as risky as very high utilization.
    df["thin_file_flag"] = (df["num_credit_lines"] < 3).astype(int)

    return df


ENGINEERED_NUMERIC_FEATURES = ["loan_to_income", "delinquency_score", "thin_file_flag"]


def get_feature_columns() -> list[str]:
    return NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build the sklearn ColumnTransformer used ahead of the estimator.

    Numeric features: median-imputed then standardized.
    Categorical features: most-frequent-imputed then one-hot encoded.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature-prep entry point: engineer then select model columns."""
    df = add_engineered_features(df)
    return df[get_feature_columns()]
