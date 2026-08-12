"""
api/app.py
----------
Flask REST API for serving real-time credit-risk predictions.

Endpoints:
    GET  /health         -> liveness + model version check
    GET  /model/metadata -> full training metadata for the currently loaded model
    POST /predict         -> score a single applicant

Run locally:
    python -m api.app
    # or, for production-style serving:
    gunicorn -w 2 -b 0.0.0.0:8000 api.app:app

The model is loaded once at process startup (see `_load_model`), not per
request, and a 503 is returned with a clear error if no trained model
artifact is present - this keeps failure modes explicit rather than
crashing the process.
"""

from __future__ import annotations

import logging

from flask import Flask, jsonify, request

from src.predict import CreditRiskModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("credit-risk-api")

app = Flask(__name__)

_model_instance: CreditRiskModel | None = None
_load_error: str | None = None


def _load_model() -> None:
    global _model_instance, _load_error
    try:
        _model_instance = CreditRiskModel()
        logger.info("Model loaded: version=%s", _model_instance.metadata["model_version"])
    except FileNotFoundError as exc:
        _load_error = str(exc)
        logger.warning("Model not loaded at startup: %s", exc)


_load_model()

REQUIRED_FIELDS = [
    "age",
    "annual_income",
    "employment_length_years",
    "credit_score",
    "credit_utilization",
    "num_credit_lines",
    "num_late_payments_2yr",
    "debt_to_income",
    "loan_amount",
    "loan_term_months",
    "previous_defaults",
    "home_ownership",
    "loan_purpose",
    "inquiries_last_6mo",
]


@app.route("/health", methods=["GET"])
def health():
    if _model_instance is None:
        return jsonify({"status": "degraded", "model_loaded": False, "error": _load_error}), 503
    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "model_version": _model_instance.metadata["model_version"],
        }
    )


@app.route("/model/metadata", methods=["GET"])
def model_metadata():
    if _model_instance is None:
        return jsonify({"error": "Model not loaded", "detail": _load_error}), 503
    return jsonify(_model_instance.metadata)


@app.route("/predict", methods=["POST"])
def predict():
    if _model_instance is None:
        return jsonify({"error": "Model not loaded", "detail": _load_error}), 503

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return jsonify({"error": "Missing required fields.", "missing_fields": missing}), 422

    try:
        result = _model_instance.predict_one(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception:
        logger.exception("Unexpected error during prediction")
        return jsonify({"error": "Internal error while scoring applicant."}), 500

    logger.info("Scored applicant: probability=%s tier=%s", result["default_probability"], result["risk_tier"])
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
