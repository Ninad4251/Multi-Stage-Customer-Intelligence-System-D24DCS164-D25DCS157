"""Data Preprocessing Module — Stage 4
====================================
Handles all data cleaning, type fixing, encoding, and scaling
to transform raw CSV data into ML-ready features.

Pipeline Steps:
    1. Load dataset & validate schema
    2. Fix data types (TotalCharges: str → float)
    3. Handle missing values (drop 11 rows with NaN TotalCharges)
    4. Drop irrelevant columns (customerID)
    5. Encode binary columns (gender, Partner, etc.)
    6. One-hot encode multi-class categoricals (Contract, InternetService, etc.)
    7. Scale continuous features (tenure, MonthlyCharges, TotalCharges)
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

from src.utils import (
    BINARY_MAP,
    SCALE_COLS,
    DROP_COLS,
    TARGET_COL,
    DATASET_PATH,
    SCALER_PATH,
    FEATURE_COLS_PATH,
    setup_logger,
    validate_dataframe,
)

logger = setup_logger("preprocessing")


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — Load Dataset
# ──────────────────────────────────────────────────────────────────────────────
def load_dataset(path=None):
    """Load the IBM Telco Customer Churn dataset from CSV.

    Parameters
    ----------
    path : str or Path, optional
        Path to the CSV file. Defaults to the project dataset path.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    path = path or DATASET_PATH
    logger.info(f"Loading dataset from: {path}")

    df = pd.read_csv(str(path))
    logger.info(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    logger.info(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Fix Data Types
# ──────────────────────────────────────────────────────────────────────────────
def fix_data_types(df):
    """Convert TotalCharges from string to numeric.
    The raw dataset stores TotalCharges as object dtype with some empty strings.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with raw dtypes.

    Returns
    -------
    pd.DataFrame
        DataFrame with corrected dtypes.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    n_missing = df["TotalCharges"].isnull().sum()
    logger.info(f"TotalCharges converted to numeric. Missing values: {n_missing}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — Handle Missing Values
# ──────────────────────────────────────────────────────────────────────────────
def handle_missing(df):
    """Drop rows with missing TotalCharges (11 rows, 0.15% of data).
    These are new customers with tenure=0 and empty TotalCharges.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame without missing values.
    """
    df = df.copy()
    n_before = len(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    n_dropped = n_before - len(df)

    logger.info(f"Dropped {n_dropped} rows with missing values. Remaining: {len(df):,}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Drop Irrelevant Columns
# ──────────────────────────────────────────────────────────────────────────────
def drop_irrelevant(df, columns_to_drop=None):
    """Remove columns that have no predictive value (e.g., customerID).

    Parameters
    ----------
    df : pd.DataFrame
    columns_to_drop : list, optional
        Columns to remove. Defaults to DROP_COLS.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    columns_to_drop = columns_to_drop or DROP_COLS

    cols_present = [c for c in columns_to_drop if c in df.columns]
    if cols_present:
        df.drop(columns=cols_present, inplace=True)
        logger.info(f"Dropped columns: {cols_present}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Encode Binary Columns
# ──────────────────────────────────────────────────────────────────────────────
def encode_binary(df, binary_map=None):
    """Map binary text columns to 0/1 integers.

    Parameters
    ----------
    df : pd.DataFrame
    binary_map : dict, optional
        Mapping of column names to {value: int} dicts.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    binary_map = binary_map or BINARY_MAP

    for col, mapping in binary_map.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    encoded_cols = [c for c in binary_map if c in df.columns]
    logger.info(f"Binary-encoded {len(encoded_cols)} columns: {encoded_cols}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 6 — One-Hot Encode Multi-Class Categoricals
# ──────────────────────────────────────────────────────────────────────────────
def encode_categorical(df):
    """One-hot encode remaining object-type columns (drop_first to avoid multicollinearity).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        logger.info(f"One-hot encoded {len(cat_cols)} columns: {cat_cols}")
        logger.info(f"Shape after encoding: {df.shape}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 7 — Scale Continuous Features
# ──────────────────────────────────────────────────────────────────────────────
def scale_features(df, scaler=None, fit=True, scale_cols=None):
    """Apply StandardScaler to continuous numerical columns.

    Parameters
    ----------
    df : pd.DataFrame
    scaler : StandardScaler, optional
        Pre-fitted scaler. If None, creates a new one.
    fit : bool
        If True, fit the scaler on df. If False, transform only (requires pre-fitted scaler).
    scale_cols : list, optional
        Columns to scale. Defaults to SCALE_COLS.

    Returns
    -------
    tuple[pd.DataFrame, StandardScaler]
        Scaled DataFrame and the fitted scaler.
    """
    df = df.copy()
    scale_cols = scale_cols or SCALE_COLS
    cols_present = [c for c in scale_cols if c in df.columns]

    if not cols_present:
        logger.warning("No scaling columns found in DataFrame.")
        return df, scaler

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        df[cols_present] = scaler.fit_transform(df[cols_present])
        logger.info(f"Fitted & transformed scaler on: {cols_present}")
    else:
        df[cols_present] = scaler.transform(df[cols_present])
        logger.info(f"Transformed (pre-fitted) scaler on: {cols_present}")

    return df, scaler


# ──────────────────────────────────────────────────────────────────────────────
# Full Pipeline
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_pipeline(path=None, save_artifacts=True):
    """Run the complete preprocessing pipeline from raw CSV to ML-ready DataFrame.

    Parameters
    ----------
    path : str or Path, optional
        Path to CSV file.
    save_artifacts : bool
        If True, save scaler and feature columns to models/ directory.

    Returns
    -------
    tuple[pd.DataFrame, StandardScaler, list]
        (preprocessed DataFrame, fitted scaler, feature column names)
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE — START")
    logger.info("="* 60)

    # Step 1: Load
    df = load_dataset(path)

    # Step 2: Fix types
    df = fix_data_types(df)

    # Step 3: Handle missing
    df = handle_missing(df)

    # Step 4: Drop irrelevant
    df = drop_irrelevant(df)

    # Step 5: Encode binary
    df = encode_binary(df)

    # Step 6: One-hot encode
    df = encode_categorical(df)

    # Step 7: Scale
    df, scaler = scale_features(df, fit=True)

    # Extract feature columns (excluding target)
    feature_cols = [c for c in df.columns if c != TARGET_COL]

    if save_artifacts:
        joblib.dump(scaler, str(SCALER_PATH))
        joblib.dump(feature_cols, str(FEATURE_COLS_PATH))
        logger.info(f"Saved scaler → {SCALER_PATH}")
        logger.info(f"Saved feature columns ({len(feature_cols)}) → {FEATURE_COLS_PATH}")

    logger.info("="* 60)
    logger.info(f"PREPROCESSING COMPLETE — Shape: {df.shape}")
    logger.info("="* 60)

    return df, scaler, feature_cols


def preprocess_new_data(df_raw, scaler=None, feature_cols=None):
    """Preprocess new/unseen customer data for prediction.
    Uses pre-fitted scaler and ensures columns match training data.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw customer data (same schema as original CSV, minus 'Churn').
    scaler : StandardScaler, optional
        Pre-fitted scaler. Loads from disk if None.
    feature_cols : list, optional
        Expected feature columns from training. Loads from disk if None.

    Returns
    -------
    pd.DataFrame
        Preprocessed DataFrame ready for model.predict().
    """
    if scaler is None:
        scaler = joblib.load(str(SCALER_PATH))
    if feature_cols is None:
        feature_cols = joblib.load(str(FEATURE_COLS_PATH))

    df = df_raw.copy()

    # Fix types
    if "TotalCharges"in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # Fill missing TotalCharges with median (for new data we don't drop)
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Drop irrelevant
    df = drop_irrelevant(df)

    # Remove Churn if present (it's the target, not a feature)
    if TARGET_COL in df.columns:
        df = df.drop(columns=[TARGET_COL])

    # Encode binary (only columns that exist and are still strings)
    binary_map_no_target = {k: v for k, v in BINARY_MAP.items() if k != TARGET_COL}
    for col, mapping in binary_map_no_target.items():
        if col in df.columns and df[col].dtype == "object":
            df[col] = df[col].map(mapping)

    # One-hot encode
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Align columns with training data
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_cols]

    # Scale continuous features
    scale_cols_present = [c for c in SCALE_COLS if c in df.columns]
    if scale_cols_present:
        df[scale_cols_present] = scaler.transform(df[scale_cols_present])

    return df
