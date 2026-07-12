#  API Documentation

## Base URL
```
http://localhost:8000
```

## Authentication
Currently, the API does not require authentication. For production, implement API key or OAuth2.

---

## Endpoints

### 1. Health Check

```
GET /health
```

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "version": "1.0.0"}
```

**Status Codes:**
- `200`: System is healthy

---

### 2. Single Customer Prediction

```
POST /predict
```

Predict churn for a single customer.

**Request Body:**
```json
{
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
    "TotalCharges": 1917.60
}
```

**Response:**
```json
{
    "churn_prediction": 1,
    "churn_label": "Yes",
    "churn_probability": 0.7234,
    "churn_probability_pct": "72.3%",
    "risk_tier": "High Risk",
    "segment": "At-Risk",
    "recommendation": "URGENT: Offer 25% loyalty discount + dedicated account manager contact"}
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json"\
  -d '{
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
    "TotalCharges": 1917.60
  }'```

**Status Codes:**
- `200`: Prediction successful
- `422`: Validation error (missing/invalid fields)
- `503`: Model not loaded

---

### 3. Batch Prediction

```
POST /predict/batch
```

Upload a CSV file for batch churn predictions.

**Request:**
- Content-Type: `multipart/form-data`
- Body: CSV file upload (field name: `file`)

**Response:**
```json
{
    "summary": {
        "total_customers": 100,
        "predicted_churn": 27,
        "churn_rate_pct": 27.0,
        "high_risk_count": 15,
        "medium_risk_count": 12,
        "low_risk_count": 73
    },
    "predictions": [
        {
            "customerID": "7590-VHVEG",
            "churn_prediction": 0,
            "churn_label": "No",
            "churn_probability": 0.1234,
            "risk_tier": "Low Risk",
            "segment": "Loyal",
            "recommendation": "Enrol in VIP loyalty programme..."}
    ]
}
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -F "file=@customers.csv"```

**Status Codes:**
- `200`: Batch prediction successful
- `400`: Invalid CSV file
- `422`: Missing file
- `503`: Model not loaded

---

### 4. Model Information

```
GET /model/info
```

**Response:**
```json
{
    "model_type": "XGBClassifier",
    "n_features": 33,
    "feature_names": ["tenure", "MonthlyCharges", ...],
    "has_segmentation": true
}
```

**Status Codes:**
- `200`: Success
- `503`: Model not loaded

---

## Interactive Documentation

The API provides auto-generated interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Error Responses

All errors follow this format:
```json
{
    "detail": "Error description message"}
```

| Status Code | Description |
|-------------|-------------|
| `200` | Success |
| `400` | Bad request (invalid input) |
| `422` | Validation error |
| `500` | Internal server error |
| `503` | Service unavailable (model not loaded) |

---

## Rate Limits

No rate limits are enforced by default. For production, consider adding rate limiting via middleware or API gateway.

---

## CSV Format

For batch predictions, the CSV should match the IBM Telco Customer Churn dataset schema:

| Column | Type | Values |
|--------|------|--------|
| customerID | string | Unique identifier |
| gender | string | Male, Female |
| SeniorCitizen | int | 0, 1 |
| Partner | string | Yes, No |
| Dependents | string | Yes, No |
| tenure | int | 0–72 |
| PhoneService | string | Yes, No |
| MultipleLines | string | Yes, No, No phone service |
| InternetService | string | DSL, Fiber optic, No |
| OnlineSecurity | string | Yes, No, No internet service |
| OnlineBackup | string | Yes, No, No internet service |
| DeviceProtection | string | Yes, No, No internet service |
| TechSupport | string | Yes, No, No internet service |
| StreamingTV | string | Yes, No, No internet service |
| StreamingMovies | string | Yes, No, No internet service |
| Contract | string | Month-to-month, One year, Two year |
| PaperlessBilling | string | Yes, No |
| PaymentMethod | string | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| MonthlyCharges | float | 18.0–120.0 |
| TotalCharges | float | 18.0–9000.0 |
