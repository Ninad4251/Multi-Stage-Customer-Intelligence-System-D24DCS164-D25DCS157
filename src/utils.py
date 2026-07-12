"""Utility module — Constants, logging, and helper functions.
==========================================================
Centralizes all shared constants, column definitions, and logging
configuration used across the entire pipeline.
"""
import logging
import os
import sys
from pathlib import Path

# ─── Project Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
DATASET_PATH = DATASET_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Model Artifact Paths ────────────────────────────────────────────────────
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
KMEANS_PATH = MODELS_DIR / "kmeans_model.pkl"
FEATURE_COLS_PATH = MODELS_DIR / "feature_columns.pkl"
TRAINING_RESULTS_PATH = MODELS_DIR / "training_results.pkl"
LABEL_ENCODERS_PATH = MODELS_DIR / "label_encoders.pkl"
# ─── Column Definitions ──────────────────────────────────────────────────────
# Binary columns to encode with simple mapping
BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
    "Churn": {"No": 0, "Yes": 1},
}

# Continuous numerical columns to scale
SCALE_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Target column
TARGET_COL = "Churn"# Columns to drop (non-predictive)
DROP_COLS = ["customerID"]

# Service columns used for service_count feature
SERVICE_KEYWORDS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Risk tier thresholds
RISK_HIGH_THRESHOLD = 0.70
RISK_MEDIUM_THRESHOLD = 0.40

# Segmentation
N_CLUSTERS = 4
SEGMENTATION_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "service_count",
    "customer_value",
    "churn_probability",
]

# ─── Feature Definitions for Manual Input ─────────────────────────────────────
CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

NUMERICAL_RANGES = {
    "SeniorCitizen": {"min": 0, "max": 1, "step": 1, "default": 0},
    "tenure": {"min": 0, "max": 72, "step": 1, "default": 12},
    "MonthlyCharges": {"min": 18.0, "max": 120.0, "step": 0.5, "default": 50.0},
    "TotalCharges": {"min": 18.0, "max": 9000.0, "step": 10.0, "default": 600.0},
}


# ─── Logging ──────────────────────────────────────────────────────────────────
def setup_logger(name: str = "customer_intelligence", log_file: str = None) -> logging.Logger:
    """Configure and return a logger with both console and file handlers.

    Parameters
    ----------
    name : str
        Logger name.
    log_file : str, optional
        Path to log file. Defaults to logs/app.log.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Formatter
    fmt = logging.Formatter(
        "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler (INFO+)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # File handler (DEBUG+)
    if log_file is None:
        log_file = str(LOGS_DIR / "app.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


# ─── DataFrame Validation ─────────────────────────────────────────────────────
def validate_dataframe(df, required_cols=None):
    """Validate that a DataFrame has expected columns and is not empty.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to validate.
    required_cols : list, optional
        List of required column names.

    Returns
    -------
    bool
        True if valid.

    Raises
    ------
    ValueError
        If validation fails.
    """
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None.")

    if required_cols:
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    return True


def get_sample_customer():
    """Return a sample customer dict for demonstration purposes."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 24,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 1917.60,
    }
