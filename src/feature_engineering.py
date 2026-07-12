"""Feature Engineering Module — Stage 5
=====================================
Creates business-meaningful derived features and performs
feature importance ranking for selection.

Engineered Features:
    - charges_per_month: Spending intensity (MonthlyCharges / (tenure + 1))
    - customer_value: Proxy lifetime value (tenure × MonthlyCharges)
    - service_count: Number of add-on services subscribed
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.utils import SERVICE_KEYWORDS, TARGET_COL, setup_logger

logger = setup_logger("feature_engineering")


def create_engineered_features(df):
    """Create business-meaningful derived features.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame (encoded + scaled).

    Returns
    -------
    pd.DataFrame
        DataFrame with 3 new engineered features appended.
    """
    df = df.copy()

    # 1. Spending intensity: MonthlyCharges per tenure month
    df["charges_per_month"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # 2. Proxy lifetime value: tenure × MonthlyCharges
    df["customer_value"] = df["tenure"] * df["MonthlyCharges"]

    # 3. Service count: sum of subscribed add-on services
    service_yes_cols = [
        c for c in df.columns
        if any(s in c for s in SERVICE_KEYWORDS) and c.endswith("_Yes")
    ]
    df["service_count"] = df[service_yes_cols].sum(axis=1) if service_yes_cols else 0

    logger.info("Engineered features created:")
    logger.info("charges_per_month : spending intensity (Monthly / (tenure + 1))")
    logger.info("customer_value    : proxy lifetime value (tenure × monthly)")
    logger.info(f"service_count     : count of {len(service_yes_cols)} service columns")
    logger.info(f"New shape: {df.shape}")

    return df


def select_features(X, y, n_top=15):
    """Rank features by Random Forest importance and return top N.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    n_top : int
        Number of top features to return.

    Returns
    -------
    tuple[pd.DataFrame, list]
        (importance DataFrame sorted desc, list of top feature names)
    """
    logger.info(f"Running feature selection (RF importance, top {n_top})...")

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    top_features = importance_df.head(n_top)["Feature"].tolist()

    logger.info(f"Top {n_top} features selected:")
    for i, row in importance_df.head(n_top).iterrows():
        logger.debug(f"{i + 1:2d}. {row['Feature']:30s}  {row['Importance']:.4f}")

    return importance_df, top_features


def get_feature_importance(model, feature_names):
    """Extract feature importances from a trained tree-based model.

    Parameters
    ----------
    model : sklearn estimator
        Trained model with `feature_importances_` attribute.
    feature_names : list
        Feature column names.

    Returns
    -------
    pd.DataFrame
        DataFrame with Feature and Importance columns, sorted descending.
    """
    if not hasattr(model, "feature_importances_"):
        logger.warning("Model does not support feature_importances_. Returning empty.")
        return pd.DataFrame(columns=["Feature", "Importance"])

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    return importance_df
