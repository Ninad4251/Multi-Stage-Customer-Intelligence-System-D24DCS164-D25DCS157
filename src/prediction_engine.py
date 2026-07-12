"""Prediction Engine — Unified prediction interface
=================================================
Handles both single-customer and batch predictions,
transforming raw input data through the full pipeline.
"""
import pandas as pd
import numpy as np
import joblib

from src.utils import (
    BEST_MODEL_PATH,
    SCALER_PATH,
    FEATURE_COLS_PATH,
    KMEANS_PATH,
    setup_logger,
)
from src.data_preprocessing import preprocess_new_data
from src.feature_engineering import create_engineered_features
from src.customer_intelligence import (
    assign_risk_tier,
    generate_recommendation,
    assign_segment_for_new_data,
)

logger = setup_logger("prediction_engine")


class PredictionEngine:
    """Unified prediction engine that loads all model artifacts and provides
    methods for single and batch predictions.
    """
    def __init__(self, model=None, scaler=None, feature_cols=None, kmeans=None):
        """Initialize the prediction engine.

        Parameters
        ----------
        model : sklearn estimator, optional
            Trained model. Loads from disk if None.
        scaler : StandardScaler, optional
        feature_cols : list, optional
        kmeans : KMeans, optional
        """
        self.model = model or joblib.load(str(BEST_MODEL_PATH))
        self.scaler = scaler or joblib.load(str(SCALER_PATH))
        self.feature_cols = feature_cols or joblib.load(str(FEATURE_COLS_PATH))

        try:
            self.kmeans = kmeans or joblib.load(str(KMEANS_PATH))
        except FileNotFoundError:
            self.kmeans = None
            logger.warning("KMeans model not found. Segmentation unavailable.")

        logger.info("PredictionEngine initialized successfully.")
        logger.info(f"Model type: {type(self.model).__name__}")
        logger.info(f"Features: {len(self.feature_cols)} columns")

    def predict_single(self, customer_data):
        """Predict churn for a single customer.

        Parameters
        ----------
        customer_data : dict
            Customer features as {column_name: value}.

        Returns
        -------
        dict
            {
                churn_prediction: 0 or 1,
                churn_probability: float,
                risk_tier: str,
                segment: str,
                recommendation: str,
            }
        """
        logger.info("Single customer prediction...")

        # Convert to DataFrame
        df_raw = pd.DataFrame([customer_data])

        # Preprocess
        df_processed = preprocess_new_data(df_raw, self.scaler, self.feature_cols)

        # Add engineered features
        df_processed = create_engineered_features(df_processed)

        # Align columns
        for col in self.feature_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[self.feature_cols]

        # Predict
        churn_pred = int(self.model.predict(df_processed)[0])
        churn_prob = float(self.model.predict_proba(df_processed)[0][1])
        risk = assign_risk_tier(churn_prob)

        # Segment (simplified for single prediction)
        segment = self._assign_single_segment(churn_prob, customer_data)

        # Recommendation
        rec = generate_recommendation({
            "churn_probability": churn_prob,
            "segment": segment,
        })

        result = {
            "churn_prediction": churn_pred,
            "churn_label": "Yes" if churn_pred == 1 else "No",
            "churn_probability": round(churn_prob, 4),
            "churn_probability_pct": f"{churn_prob * 100:.1f}%",
            "risk_tier": risk,
            "segment": segment,
            "recommendation": rec,
        }

        logger.info(f"Result: Churn={result['churn_label']}, "f"Prob={result['churn_probability_pct']}, Risk={risk}")

        return result

    def predict_batch(self, df_raw):
        """Predict churn for a batch of customers from a DataFrame.

        Parameters
        ----------
        df_raw : pd.DataFrame
            Raw customer data (same schema as training CSV, optionally without 'Churn').

        Returns
        -------
        pd.DataFrame
            Original data + prediction columns (churn_prediction, churn_probability,
            risk_tier, segment, recommendation).
        """
        logger.info(f"Batch prediction for {len(df_raw)} customers...")

        # Preprocess
        df_processed = preprocess_new_data(df_raw.copy(), self.scaler, self.feature_cols)

        # Add engineered features
        df_processed = create_engineered_features(df_processed)

        # Align columns
        for col in self.feature_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[self.feature_cols]

        # Predict
        churn_pred = self.model.predict(df_processed)
        churn_prob = self.model.predict_proba(df_processed)[:, 1]

        # Build result DataFrame
        df_result = df_raw.copy()
        df_result["churn_prediction"] = churn_pred
        df_result["churn_label"] = np.where(churn_pred == 1, "Yes", "No")
        df_result["churn_probability"] = np.round(churn_prob, 4)
        df_result["risk_tier"] = pd.Series(churn_prob).apply(assign_risk_tier).values

        # Segment
        df_result = self._assign_batch_segments(df_result)

        # Recommendations
        df_result["recommendation"] = df_result.apply(generate_recommendation, axis=1)

        logger.info(f"Batch prediction complete.")
        logger.info(f"Churn rate: {(churn_pred == 1).mean() * 100:.1f}%")
        logger.info(f"Risk distribution: {df_result['risk_tier'].value_counts().to_dict()}")

        return df_result

    def _assign_single_segment(self, churn_prob, customer_data):
        """Assign segment for a single customer based on heuristics."""
        tenure = customer_data.get("tenure", 0)
        monthly = customer_data.get("MonthlyCharges", 0)

        if churn_prob >= 0.40:
            return "At-Risk"
        elif tenure >= 48:
            return "Loyal"
        elif monthly >= 80:
            return "Premium"
        else:
            return "Inactive"

    def _assign_batch_segments(self, df):
        """Assign segments for batch data."""
        df = df.copy()

        if self.kmeans is not None and all(
            f in df.columns for f in ["tenure", "MonthlyCharges", "churn_probability"]
        ):
            try:
                df = assign_segment_for_new_data(df, self.kmeans)
            except Exception as e:
                logger.warning(f"Segmentation failed: {e}. Using heuristic segmentation.")
                df["segment"] = df.apply(
                    lambda row: self._assign_single_segment(
                        row.get("churn_probability", 0), row
                    ),
                    axis=1,
                )
        else:
            df["segment"] = df.apply(
                lambda row: self._assign_single_segment(
                    row.get("churn_probability", 0), row
                ),
                axis=1,
            )

        return df

    def get_model_info(self):
        """Return metadata about the loaded model.

        Returns
        -------
        dict
        """
        return {
            "model_type": type(self.model).__name__,
            "n_features": len(self.feature_cols),
            "feature_names": self.feature_cols,
            "has_segmentation": self.kmeans is not None,
        }
