"""
train.py
--------
Trains the credit-risk default classifier and saves versioned artifacts:
  - models/model.joblib          (fitted estimator)
  - models/preprocessor.joblib   (fitted ColumnTransformer)
  - models/model_metadata.json   (version, timestamp, params, metrics, data hash)

Usage:
    python -m src.train
    python -m src.train --data data/credit_risk.csv --model-version 1.1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score

from src import config
from src.features import build_preprocessor, prepare_features


def _hash_dataframe(df: pd.DataFrame) -> str:
    """Cheap content hash so metadata records exactly which data trained the model."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()[:16]


def load_training_data(path=None) -> pd.DataFrame:
    path = path or config.TRAIN_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No training data found at {path}. Generate it first with:\n"
            f"  python -m src.data_generation --n-rows 15000 --out {path}"
        )
    return pd.read_csv(path)


def train(
    data_path=None,
    model_version: str = "1.0.0",
) -> dict:
    df = load_training_data(data_path)
    data_hash = _hash_dataframe(df)

    X = prepare_features(df)
    y = df[config.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    model = GradientBoostingClassifier(**config.MODEL_PARAMS)

    # 5-fold cross-validation on the training split for a more robust
    # generalization estimate before touching the held-out test set.
    cv_scores = cross_val_score(model, X_train_t, y_train, cv=5, scoring="roc_auc")

    model.fit(X_train_t, y_train)

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train_t)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test_t)[:, 1])

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(preprocessor, config.PREPROCESSOR_PATH)

    metadata = {
        "model_version": model_version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "training_data_path": str(data_path or config.TRAIN_DATA_PATH),
        "training_data_hash": data_hash,
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "model_type": "GradientBoostingClassifier",
        "model_params": config.MODEL_PARAMS,
        "features": list(X.columns),
        "metrics": {
            "train_roc_auc": round(float(train_auc), 4),
            "test_roc_auc": round(float(test_auc), 4),
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
        },
        "min_acceptable_roc_auc": config.MIN_ACCEPTABLE_ROC_AUC,
        "quality_gate_passed": bool(test_auc >= config.MIN_ACCEPTABLE_ROC_AUC),
    }

    with open(config.METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(metadata, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit-risk model.")
    parser.add_argument("--data", type=str, default=None, help="Path to training CSV.")
    parser.add_argument("--model-version", type=str, default="1.0.0")
    args = parser.parse_args()

    from pathlib import Path

    data_path = Path(args.data) if args.data else None
    metadata = train(data_path=data_path, model_version=args.model_version)

    if not metadata["quality_gate_passed"]:
        raise SystemExit(
            f"Quality gate FAILED: test ROC AUC {metadata['metrics']['test_roc_auc']} "
            f"< required {metadata['min_acceptable_roc_auc']}"
        )


if __name__ == "__main__":
    main()
