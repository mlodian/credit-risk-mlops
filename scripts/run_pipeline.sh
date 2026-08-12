#!/usr/bin/env bash
# run_pipeline.sh
# ----------------
# Runs the full pipeline end-to-end: generate data -> train -> evaluate ->
# generate a "production" sample -> check for drift -> run tests.
#
# Usage: bash scripts/run_pipeline.sh

set -euo pipefail

echo "=== 1/6 Generating training data ==="
python -m src.data_generation --n-rows 15000 --out data/credit_risk.csv

echo ""
echo "=== 2/6 Training model ==="
python -m src.train --model-version 1.0.0

echo ""
echo "=== 3/6 Evaluating model ==="
python -m src.evaluate

echo ""
echo "=== 4/6 Generating drifted production sample ==="
python -m src.data_generation --n-rows 3000 --out data/production_sample.csv --drift

echo ""
echo "=== 5/6 Running drift monitoring ==="
python -m src.monitor_drift

echo ""
echo "=== 6/6 Running test suite ==="
python -m unittest discover -s tests -v

echo ""
echo "Pipeline complete. Artifacts:"
echo "  models/model.joblib, models/preprocessor.joblib, models/model_metadata.json"
echo "  reports/evaluation_report.json, reports/drift_report.json, reports/*.png"
