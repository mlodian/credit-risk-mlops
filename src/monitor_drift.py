"""
monitor_drift.py
-----------------
Compares a "production" data sample against the original training
distribution using the Population Stability Index (PSI), a standard
metric in credit-risk model governance for detecting when a model's
input population has shifted enough to warrant investigation or
retraining.

PSI is computed per-feature using training-set deciles as fixed bins,
then applied to the production sample - this is the industry-standard
approach used in credit scorecard monitoring.

Usage:
    python -m src.monitor_drift
    python -m src.monitor_drift --production data/production_sample.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config


def _psi_for_feature(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute PSI for a single numeric feature.

    expected: reference (training) distribution
    actual:   comparison (production) distribution
    """
    expected = expected.dropna()
    actual = actual.dropna()

    # Build bin edges from the expected (training) distribution's quantiles.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0  # not enough variation to bin meaningfully

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)

    expected_pct = np.clip(expected_counts / max(expected_counts.sum(), 1), 1e-6, None)
    actual_pct = np.clip(actual_counts / max(actual_counts.sum(), 1), 1e-6, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def _psi_for_categorical(expected: pd.Series, actual: pd.Series) -> float:
    categories = sorted(set(expected.dropna().unique()) | set(actual.dropna().unique()))
    expected_pct = np.clip(
        expected.value_counts(normalize=True).reindex(categories, fill_value=0).values, 1e-6, None
    )
    actual_pct = np.clip(
        actual.value_counts(normalize=True).reindex(categories, fill_value=0).values, 1e-6, None
    )
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def _status_for_psi(psi: float) -> str:
    if psi >= config.PSI_ALERT_THRESHOLD:
        return "ALERT"
    if psi >= config.PSI_WARNING_THRESHOLD:
        return "WARNING"
    return "STABLE"


def run_drift_check(training_path=None, production_path=None) -> dict:
    training_path = training_path or config.TRAIN_DATA_PATH
    production_path = production_path or config.PRODUCTION_SAMPLE_PATH

    if not training_path.exists():
        raise FileNotFoundError(f"Training data not found at {training_path}")
    if not production_path.exists():
        raise FileNotFoundError(
            f"Production sample not found at {production_path}. Generate one with:\n"
            f"  python -m src.data_generation --n-rows 3000 --out {production_path} --drift"
        )

    train_df = pd.read_csv(training_path)
    prod_df = pd.read_csv(production_path)

    feature_results = {}
    for col in config.NUMERIC_FEATURES:
        psi = _psi_for_feature(train_df[col], prod_df[col])
        feature_results[col] = {"psi": round(psi, 4), "status": _status_for_psi(psi), "type": "numeric"}

    for col in config.CATEGORICAL_FEATURES:
        psi = _psi_for_categorical(train_df[col], prod_df[col])
        feature_results[col] = {"psi": round(psi, 4), "status": _status_for_psi(psi), "type": "categorical"}

    n_alert = sum(1 for v in feature_results.values() if v["status"] == "ALERT")
    n_warning = sum(1 for v in feature_results.values() if v["status"] == "WARNING")

    if n_alert > 0:
        overall_status = "ALERT"
        recommendation = (
            f"{n_alert} feature(s) show significant population shift (PSI >= "
            f"{config.PSI_ALERT_THRESHOLD}). Recommend retraining and reviewing "
            f"model performance on recent labeled data before continued use."
        )
    elif n_warning > 0:
        overall_status = "WARNING"
        recommendation = (
            f"{n_warning} feature(s) show moderate shift (PSI >= {config.PSI_WARNING_THRESHOLD}). "
            f"Recommend increased monitoring frequency; retraining not yet required."
        )
    else:
        overall_status = "STABLE"
        recommendation = "No significant population drift detected. Continue standard monitoring cadence."

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_data_path": str(training_path),
        "production_data_path": str(production_path),
        "n_training_rows": int(len(train_df)),
        "n_production_rows": int(len(prod_df)),
        "overall_status": overall_status,
        "recommendation": recommendation,
        "thresholds": {
            "warning": config.PSI_WARNING_THRESHOLD,
            "alert": config.PSI_ALERT_THRESHOLD,
        },
        "features": feature_results,
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.DRIFT_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2))
    print("\nPer-feature PSI:")
    for name, result in sorted(feature_results.items(), key=lambda kv: -kv[1]["psi"]):
        print(f"  {name:28s} PSI={result['psi']:.4f}  [{result['status']}]")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSI-based drift monitoring.")
    parser.add_argument("--training", type=str, default=None)
    parser.add_argument("--production", type=str, default=None)
    args = parser.parse_args()

    from pathlib import Path

    run_drift_check(
        training_path=Path(args.training) if args.training else None,
        production_path=Path(args.production) if args.production else None,
    )


if __name__ == "__main__":
    main()
