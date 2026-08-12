"""
evaluate.py
-----------
Loads the trained model + preprocessor, re-evaluates on a held-out split
of the training data, and writes:
  - reports/evaluation_report.json
  - reports/roc_curve.png
  - reports/confusion_matrix.png
  - reports/feature_importance.png

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src import config
from src.features import prepare_features


def evaluate() -> dict:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run `python -m src.train` first.")

    model = joblib.load(config.MODEL_PATH)
    preprocessor = joblib.load(config.PREPROCESSOR_PATH)

    import pandas as pd

    df = pd.read_csv(config.TRAIN_DATA_PATH)
    X = prepare_features(df)
    y = df[config.TARGET]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )

    X_test_t = preprocessor.transform(X_test)
    y_proba = model.predict_proba(X_test_t)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    report = {
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_proba)), 4),
        "positive_rate_actual": round(float(y_test.mean()), 4),
        "positive_rate_predicted": round(float(y_pred.mean()), 4),
        "n_test_samples": int(len(y_test)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.EVAL_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    # --- ROC curve ---
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.set_title("ROC Curve - Credit Default Model")
    fig.tight_layout()
    fig.savefig(config.ROC_CURVE_PATH, dpi=150)
    plt.close(fig)

    # --- Confusion matrix ---
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No Default", "Default"], ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix (threshold=0.5)")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)

    # --- Feature importance ---
    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:15]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(
        [feature_names[i].split("__")[-1] for i in order][::-1],
        importances[order][::-1],
        color="#2563eb",
    )
    ax.set_title("Top 15 Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(config.FEATURE_IMPORTANCE_PATH, dpi=150)
    plt.close(fig)

    print(json.dumps({k: v for k, v in report.items() if k != "classification_report"}, indent=2))
    return report


if __name__ == "__main__":
    evaluate()
