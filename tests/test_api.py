"""API endpoint tests using FastAPI TestClient.
Note: These tests require model artifacts to be present (run train_pipeline.py first).
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Only import and run tests if models exist
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

def models_exist():
    return (MODELS_DIR / "best_model.pkl").exists()


@pytest.mark.skipif(not models_exist(), reason="Model artifacts not found. Run train_pipeline.py first.")
class TestAPI:
    @pytest.fixture(autouse=True)
    def setup(self):
        from fastapi.testclient import TestClient
        from api.main import app
        with TestClient(app) as client:
            self.client = client
            yield

    def test_health_endpoint(self):
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "model_loaded"in data
        assert "version"in data

    def test_predict_endpoint(self):
        customer = {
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

        response = self.client.post("/predict", json=customer)
        assert response.status_code == 200

        data = response.json()
        assert "churn_prediction"in data
        assert "churn_probability"in data
        assert "risk_tier"in data
        assert "segment"in data
        assert "recommendation"in data

        assert data["churn_prediction"] in [0, 1]
        assert 0 <= data["churn_probability"] <= 1
        assert data["risk_tier"] in ["High Risk", "Medium Risk", "Low Risk"]

    def test_predict_invalid_input(self):
        response = self.client.post("/predict", json={})
        assert response.status_code == 422  # Validation error

    def test_model_info_endpoint(self):
        response = self.client.get("/model/info")
        assert response.status_code == 200

        data = response.json()
        assert "model_type"in data
        assert "n_features"in data
        assert "feature_names"in data
        assert data["n_features"] > 0

    def test_batch_predict_no_file(self):
        response = self.client.post("/predict/batch")
        assert response.status_code == 422  # Missing file
