"""Customer Intelligence Module — Stage 9
========================================
Implements the business intelligence layer:
    - Risk scoring (High / Medium / Low)
    - Customer segmentation via K-Means (Loyal / At-Risk / Inactive / Premium)
    - Rule-based retention recommendation engine
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.utils import (
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    N_CLUSTERS,
    SEGMENTATION_FEATURES,
    KMEANS_PATH,
    setup_logger,
)

logger = setup_logger("customer_intelligence")


# ──────────────────────────────────────────────────────────────────────────────
# Risk Scoring
# ──────────────────────────────────────────────────────────────────────────────
def assign_risk_tier(probability):
    """Assign a risk tier based on churn probability.

    Parameters
    ----------
    probability : float
        Churn probability (0–1).

    Returns
    -------
    str
        'High Risk', 'Medium Risk', or 'Low Risk'"""
    if probability >= RISK_HIGH_THRESHOLD:
        return "High Risk"
    elif probability >= RISK_MEDIUM_THRESHOLD:
        return "Medium Risk"
    else:
        return "Low Risk"

def assign_risk_tiers(probabilities):
    """Vectorised risk tier assignment for a Series of probabilities.

    Parameters
    ----------
    probabilities : pd.Series or array-like

    Returns
    -------
    pd.Series
    """
    return pd.Series(probabilities).apply(assign_risk_tier)


# ──────────────────────────────────────────────────────────────────────────────
# Customer Segmentation
# ──────────────────────────────────────────────────────────────────────────────
def find_optimal_k(X_seg, k_range=range(2, 9)):
    """Evaluate K-Means for multiple k values using inertia and silhouette score.

    Parameters
    ----------
    X_seg : pd.DataFrame
        Features for segmentation.
    k_range : range
        Range of k values to try.

    Returns
    -------
    dict
        {k_values, inertias, silhouette_scores}
    """
    inertias = []
    sil_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        km.fit(X_seg)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_seg, km.labels_))

    return {
        "k_values": list(k_range),
        "inertias": inertias,
        "silhouette_scores": sil_scores,
    }


def segment_customers(df, n_clusters=None, save_model=True):
    """Perform K-Means clustering and assign business segment labels.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns including segmentation features and 'churn_probability'.
    n_clusters : int, optional
        Number of clusters. Defaults to N_CLUSTERS (4).
    save_model : bool
        If True, persist the KMeans model.

    Returns
    -------
    tuple[pd.DataFrame, KMeans]
        (DataFrame with 'cluster'and 'segment'columns, fitted KMeans model)
    """
    n_clusters = n_clusters or N_CLUSTERS
    df = df.copy()

    # Select segmentation features (only those present)
    seg_features = [f for f in SEGMENTATION_FEATURES if f in df.columns]
    X_seg = df[seg_features]

    logger.info(f"Segmenting customers with K-Means (k={n_clusters})...")
    logger.info(f"Features used: {seg_features}")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    df["cluster"] = kmeans.fit_predict(X_seg)

    # Profile clusters to assign labels
    cluster_profile = df.groupby("cluster")[
        [f for f in ["tenure", "MonthlyCharges", "service_count", "churn_probability"]
         if f in df.columns]
    ].mean()

    logger.info("Cluster profiles:")
    logger.info(f"\n{cluster_profile.round(3)}")

    # Assign business labels based on cluster characteristics
    segment_labels = {}

    if "tenure"in cluster_profile.columns:
        segment_labels[cluster_profile["tenure"].idxmax()] = "Loyal"
    if "churn_probability" in cluster_profile.columns:
        segment_labels[cluster_profile["churn_probability"].idxmax()] = "At-Risk"
    if "MonthlyCharges" in cluster_profile.columns:
        segment_labels[cluster_profile["MonthlyCharges"].idxmin()] = "Inactive"
    
    # Remaining clusters → Premium
    for c in range(n_clusters):
        if c not in segment_labels:
            segment_labels[c] = "Premium"
    
    df["segment"] = df["cluster"].map(segment_labels)

    logger.info(f"Segment distribution:")
    logger.info(f"\n{df['segment'].value_counts()}")

    if save_model:
        joblib.dump(kmeans, str(KMEANS_PATH))
        logger.info(f"KMeans model saved → {KMEANS_PATH}")

    return df, kmeans


def assign_segment_for_new_data(df, kmeans=None):
    """Assign segments to new customer data using a pre-fitted KMeans model.

    Parameters
    ----------
    df : pd.DataFrame
        New data with segmentation features.
    kmeans : KMeans, optional
        Pre-fitted KMeans. Loads from disk if None.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'cluster'and 'segment'columns.
    """
    if kmeans is None:
        kmeans = joblib.load(str(KMEANS_PATH))

    df = df.copy()
    seg_features = [f for f in SEGMENTATION_FEATURES if f in df.columns]
    X_seg = df[seg_features]

    df["cluster"] = kmeans.predict(X_seg)

    # Use same logic — but since we don't have the training profile,
    # we store the cluster ID. For full labeling, use the training profile.
    # This is a simplified version for new data.
    cluster_profile = df.groupby("cluster")[
        [f for f in ["tenure", "MonthlyCharges", "churn_probability"]
         if f in df.columns]
    ].mean()

    segment_labels = {}
    if "tenure"in cluster_profile.columns and len(cluster_profile) > 0:
        segment_labels[cluster_profile["tenure"].idxmax()] = "Loyal"
    if "churn_probability" in cluster_profile.columns and len(cluster_profile) > 0:
        segment_labels[cluster_profile["churn_probability"].idxmax()] = "At-Risk"
    if "MonthlyCharges" in cluster_profile.columns and len(cluster_profile) > 0:
        segment_labels[cluster_profile["MonthlyCharges"].idxmin()] = "Inactive"
    for c in df["cluster"].unique():
        if c not in segment_labels:
            segment_labels[c] = "Premium"
    df["segment"] = df["cluster"].map(segment_labels)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Retention Recommendation Engine
# ──────────────────────────────────────────────────────────────────────────────
def generate_recommendation(row):
    """Rule-based retention recommendation engine.

    Parameters
    ----------
    row : pd.Series or dict
        Must contain 'churn_probability'and 'segment'keys.

    Returns
    -------
    str
        Personalised retention recommendation.
    """
    prob = row.get("churn_probability", 0)
    segment = row.get("segment", "Unknown")

    if prob >= 0.70:
        return "URGENT: Offer 25% loyalty discount + dedicated account manager contact"
    elif prob >= 0.40:
        if segment == "At-Risk":
            return "Offer 3-month premium service upgrade at current price"
        else:
            return "Send personalised email with loyalty rewards & contract renewal offer"
    elif segment == "Loyal":
        return "Enrol in VIP loyalty programme + early access to new features"
    elif segment == "Premium":
        return "Upsell to higher-tier plan + bundled services discount"
    else:
        return "Re-engagement campaign: highlight unused services + special bundle offer"

def generate_recommendations(df):
    """Apply recommendation engine to all rows.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'churn_probability'and 'segment'columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'recommendation'column added.
    """
    df = df.copy()
    df["recommendation"] = df.apply(generate_recommendation, axis=1)
    logger.info(f"Generated {len(df)} recommendations.")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Full Intelligence Pipeline
# ──────────────────────────────────────────────────────────────────────────────
def build_intelligence_report(df, model, feature_cols=None):
    """Full customer intelligence pipeline: predict → risk score → segment → recommend.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame (with target for training data, without for new data).
    model : sklearn estimator
        Trained classification model.
    feature_cols : list, optional
        Feature columns used by model.

    Returns
    -------
    pd.DataFrame
        DataFrame enriched with churn_probability, churn_prediction,
        risk_tier, cluster, segment, and recommendation.
    """
    df = df.copy()

    # Determine feature matrix
    if feature_cols:
        X = df[[c for c in feature_cols if c in df.columns]]
    else:
        # Exclude known non-feature columns
        exclude = {"Churn", "churn_probability", "churn_prediction",
                    "risk_tier", "cluster", "segment", "recommendation"}
        X = df[[c for c in df.columns if c not in exclude]]

    # Predictions
    df["churn_probability"] = model.predict_proba(X)[:, 1]
    df["churn_prediction"] = model.predict(X)

    # Risk scoring
    df["risk_tier"] = assign_risk_tiers(df["churn_probability"])

    # Segmentation
    df, kmeans = segment_customers(df, save_model=True)

    # Recommendations
    df = generate_recommendations(df)

    logger.info("Intelligence report complete.")
    logger.info(f"Risk distribution: {df['risk_tier'].value_counts().to_dict()}")
    logger.info(f"Segment distribution: {df['segment'].value_counts().to_dict()}")

    return df
