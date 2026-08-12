"""
config.py
---------
Central configuration: paths, feature lists, and model hyperparameters.
Keeping these in one place avoids magic strings scattered across the
pipeline and makes the project easier to adapt to a real dataset.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

TRAIN_DATA_PATH = DATA_DIR / "credit_risk.csv"
PRODUCTION_SAMPLE_PATH = DATA_DIR / "production_sample.csv"

MODEL_PATH = MODELS_DIR / "model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

EVAL_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"
DRIFT_REPORT_PATH = REPORTS_DIR / "drift_report.json"
ROC_CURVE_PATH = REPORTS_DIR / "roc_curve.png"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.png"

# --- Target / features ---------------------------------------------------
TARGET = "defaulted"
ID_COLUMN = "applicant_id"

NUMERIC_FEATURES = [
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
    "inquiries_last_6mo",
]

CATEGORICAL_FEATURES = [
    "home_ownership",
    "loan_purpose",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --- Training ------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "random_state": RANDOM_SEED,
}

# Minimum ROC AUC required to "pass" CI quality gate (see evaluate.py and
# .github/workflows/ci.yml). A real project would tune this against a
# business-approved baseline.
MIN_ACCEPTABLE_ROC_AUC = 0.75

# --- Drift monitoring ------------------------------------------------------
# Population Stability Index thresholds (industry-standard rule of thumb):
#   < 0.10            -> no significant shift
#   0.10 - 0.25        -> moderate shift, investigate
#   > 0.25             -> significant shift, retrain / alert
PSI_WARNING_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
