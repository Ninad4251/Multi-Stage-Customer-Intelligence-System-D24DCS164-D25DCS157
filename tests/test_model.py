"""Unit tests for model training and customer intelligence modules.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_training import get_models
from src.customer_intelligence import assign_risk_tier, generate_recommendation
from src.model_evaluation import compute_metrics


class TestGetModels:
    def test_returns_dict(self):
        models = get_models()
        assert isinstance(models, dict)
        assert len(models) >= 4  # At least LR, DT, RF, GB

    def test_has_expected_models(self):
        models = get_models()
        assert "Logistic Regression"in models
        assert "Decision Tree"in models
        assert "Random Forest"in models
        assert "Gradient Boosting"in models


class TestRiskScoring:
    def test_high_risk(self):
        assert assign_risk_tier(0.75) == "High Risk"
        assert assign_risk_tier(0.70) == "High Risk"
        assert assign_risk_tier(1.0) == "High Risk"

    def test_medium_risk(self):
        assert assign_risk_tier(0.50) == "Medium Risk"
        assert assign_risk_tier(0.40) == "Medium Risk"
        assert assign_risk_tier(0.69) == "Medium Risk"

    def test_low_risk(self):
        assert assign_risk_tier(0.10) == "Low Risk"
        assert assign_risk_tier(0.0) == "Low Risk"
        assert assign_risk_tier(0.39) == "Low Risk"

class TestRecommendationEngine:
    def test_urgent_recommendation(self):
        row = {"churn_probability": 0.80, "segment": "At-Risk"}
        rec = generate_recommendation(row)
        assert ""in rec
        assert "URGENT"in rec

    def test_medium_at_risk(self):
        row = {"churn_probability": 0.55, "segment": "At-Risk"}
        rec = generate_recommendation(row)
        assert ""in rec
        assert "premium"in rec.lower() or "upgrade"in rec.lower()

    def test_medium_other(self):
        row = {"churn_probability": 0.55, "segment": "Premium"}
        rec = generate_recommendation(row)
        assert ""in rec

    def test_loyal_nurture(self):
        row = {"churn_probability": 0.10, "segment": "Loyal"}
        rec = generate_recommendation(row)
        assert ""in rec
        assert "VIP"in rec

    def test_premium_upsell(self):
        row = {"churn_probability": 0.15, "segment": "Premium"}
        rec = generate_recommendation(row)
        assert ""in rec

    def test_inactive_reengage(self):
        row = {"churn_probability": 0.20, "segment": "Inactive"}
        rec = generate_recommendation(row)
        assert ""in rec


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]
        y_proba = [0.1, 0.2, 0.8, 0.9]
        metrics = compute_metrics(y_true, y_pred, y_proba)

        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["roc_auc"] == 1.0

    def test_all_wrong_predictions(self):
        y_true = [0, 0, 1, 1]
        y_pred = [1, 1, 0, 0]
        metrics = compute_metrics(y_true, y_pred)

        assert metrics["accuracy"] == 0.0

    def test_returns_dict(self):
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 1, 0]
        metrics = compute_metrics(y_true, y_pred)

        assert isinstance(metrics, dict)
        assert "accuracy"in metrics
        assert "precision"in metrics
        assert "recall"in metrics
        assert "f1"in metrics
