"""FastAPI Application — REST API for Customer Intelligence System
================================================================
Endpoints:
    GET  /health          → Health check
    POST /predict         → Single customer prediction
    POST /predict/batch   → Batch CSV upload prediction
    GET  /model/info      → Model metadata

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""
import sys
import os
import io
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    CustomerInput,
    PredictionResponse,
    BatchResponse,
    BatchPredictionSummary,
    ModelInfoResponse,
    HealthResponse,
)
from src.prediction_engine import PredictionEngine
from src.utils import setup_logger

logger = setup_logger("api")

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Intelligence API",
    description=(
        "REST API for the Multi-Stage Customer Intelligence System. ""Predicts customer churn, assigns risk tiers, segments customers, ""and generates retention recommendations."),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Prediction Engine ───────────────────────────────────────────────────
engine = None

@app.on_event("startup")
async def startup_event():
    """Load model artifacts on startup."""
    global engine
    try:
        engine = PredictionEngine()
        logger.info("Prediction engine loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load prediction engine: {e}")
        engine = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if engine else "degraded",
        model_loaded=engine is not None,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_single(customer: CustomerInput):
    """Predict churn for a single customer.

    Provide all customer features as JSON. Returns churn prediction,
    probability, risk tier, segment, and retention recommendation.
    """
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    try:
        customer_dict = customer.model_dump()
        result = engine.predict_single(customer_dict)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchResponse, tags=["Predictions"])
async def predict_batch(file: UploadFile = File(..., description="CSV file with customer data")):
    """Batch churn predictions from CSV upload.

    Upload a CSV file with customer data. Returns predictions for all customers
    along with summary statistics.
    """
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run the training pipeline first.",
        )

    # Validate file type
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {str(e)}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    try:
        df_results = engine.predict_batch(df)

        # Build summary
        total = len(df_results)
        churn_count = int((df_results["churn_prediction"] == 1).sum())
        risk_counts = df_results["risk_tier"].value_counts()

        summary = BatchPredictionSummary(
            total_customers=total,
            predicted_churn=churn_count,
            churn_rate_pct=round(churn_count / total * 100, 1),
            high_risk_count=int(risk_counts.get("High Risk", 0)),
            medium_risk_count=int(risk_counts.get("Medium Risk", 0)),
            low_risk_count=int(risk_counts.get("Low Risk", 0)),
        )

        # Convert results to list of dicts (only key columns)
        result_cols = [c for c in [
            "customerID", "churn_prediction", "churn_label", "churn_probability",
            "risk_tier", "segment", "recommendation",
        ] if c in df_results.columns]

        predictions = df_results[result_cols].to_dict(orient="records")

        return BatchResponse(summary=summary, predictions=predictions)

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get metadata about the loaded model."""
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded.",
        )

    info = engine.get_model_info()
    return ModelInfoResponse(**info)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
