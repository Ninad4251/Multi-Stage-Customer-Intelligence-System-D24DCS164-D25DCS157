"""API Schemas — Pydantic models for FastAPI request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List


class CustomerInput(BaseModel):
    """Single customer input for churn prediction."""
    gender: str = Field(..., description="Customer gender", examples=["Male"])
    SeniorCitizen: int = Field(..., ge=0, le=1, description="Is senior citizen (0/1)")
    Partner: str = Field(..., description="Has partner", examples=["Yes"])
    Dependents: str = Field(..., description="Has dependents", examples=["No"])
    tenure: int = Field(..., ge=0, le=72, description="Months with company")
    PhoneService: str = Field(..., description="Has phone service", examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["Yes"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["No"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0, description="Monthly charges in USD")
    TotalCharges: float = Field(..., ge=0, description="Total charges in USD")

    class Config:
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Single customer prediction response."""
    churn_prediction: int = Field(..., description="0 = No Churn, 1 = Churn")
    churn_label: str = Field(..., description="'Yes'or 'No'")
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    churn_probability_pct: str = Field(..., description="Probability as percentage string")
    risk_tier: str = Field(..., description="'High Risk', 'Medium Risk', or 'Low Risk'")
    segment: str = Field(..., description="Customer segment label")
    recommendation: str = Field(..., description="Retention recommendation")


class BatchPredictionSummary(BaseModel):
    """Summary statistics for batch predictions."""
    total_customers: int
    predicted_churn: int
    churn_rate_pct: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int


class BatchResponse(BaseModel):
    """Batch prediction response."""
    summary: BatchPredictionSummary
    predictions: List[dict]


class ModelInfoResponse(BaseModel):
    """Model metadata response."""
    model_type: str
    n_features: int
    feature_names: List[str]
    has_segmentation: bool


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    model_loaded: bool = True
    version: str = "1.0.0"