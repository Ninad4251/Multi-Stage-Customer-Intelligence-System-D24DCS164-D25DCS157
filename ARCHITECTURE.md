#  System Architecture

## Overview

The Multi-Stage Customer Intelligence System follows a modular, layered architecture designed for production deployment. Each layer is independent and can be tested, deployed, and scaled separately.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION LAYER                              │
│  ┌─────────────────────────┐    ┌────────────────────────────┐         │
│  │   Streamlit Dashboard   │    │    FastAPI REST API         │         │
│  │   (6 interactive pages) │    │    /predict, /batch, /info  │         │
│  │        Port 8501        │    │         Port 8000           │         │
│  └────────────┬────────────┘    └─────────────┬──────────────┘         │
│               │                               │                         │
├───────────────┼───────────────────────────────┼─────────────────────────┤
│               ▼                               ▼                         │
│                    PREDICTION ENGINE LAYER                              │
│  ┌──────────────────────────────────────────────────────────────┐      │
│  │              PredictionEngine (prediction_engine.py)          │      │
│  │  • predict_single() → Single customer prediction             │      │
│  │  • predict_batch()  → CSV batch prediction                   │      │
│  │  • Loads & manages model artifacts                           │      │
│  └────────────────────────────┬─────────────────────────────────┘      │
│                               │                                         │
├───────────────────────────────┼─────────────────────────────────────────┤
│                               ▼                                         │
│                    INTELLIGENCE LAYER                                    │
│  ┌────────────┐   ┌──────────────┐   ┌───────────────────────┐        │
│  │ Risk Tier  │   │  K-Means     │   │ Retention             │        │
│  │ Scoring    │   │ Segmentation │   │ Recommendation Engine │        │
│  │            │   │  (4 clusters)│   │ (Rule-based)          │        │
│  │ High ≥0.70 │   │  • Loyal     │   │ •  URGENT: 25% off │        │
│  │ Med  ≥0.40 │   │  • At-Risk   │   │ •  Offer upgrade   │        │
│  │ Low  <0.40 │   │  • Inactive  │   │ •  VIP programme   │        │
│  │            │   │  • Premium   │   │ •  Re-engage       │        │
│  └────────────┘   └──────────────┘   └───────────────────────┘        │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│                    ML MODEL LAYER                                       │
│  ┌──────────────────────────────────────────────────────────────┐      │
│  │              Model Training & Evaluation                      │      │
│  │  • 5 Models: LR, DT, RF, GB, XGBoost                        │      │
│  │  • Best model selection by ROC-AUC                           │      │
│  │  • 5-Fold Stratified Cross-Validation                        │      │
│  │  • Confusion matrix, classification report                   │      │
│  └────────────────────────────┬─────────────────────────────────┘      │
│                               │                                         │
├───────────────────────────────┼─────────────────────────────────────────┤
│                               ▼                                         │
│                    DATA LAYER                                           │
│  ┌──────────────────────────────────────────────────────────────┐      │
│  │  Data Preprocessing + Feature Engineering                     │      │
│  │  • TotalCharges type fix + missing value handling            │      │
│  │  • Binary encoding + one-hot encoding                        │      │
│  │  • StandardScaler on continuous features                     │      │
│  │  • Engineered: charges_per_month, customer_value, svc_count  │      │
│  └────────────────────────────┬─────────────────────────────────┘      │
│                               │                                         │
├───────────────────────────────┼─────────────────────────────────────────┤
│                               ▼                                         │
│                    STORAGE LAYER                                        │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────────────┐         │
│  │ Local Disk │   │   AWS S3     │   │ Model Artifacts      │         │
│  │ Dataset/   │   │  (Cloud)     │   │ models/              │         │
│  │ models/    │   │              │   │ • best_model.pkl     │         │
│  │ logs/      │   │              │   │ • scaler.pkl         │         │
│  │            │   │              │   │ • kmeans_model.pkl   │         │
│  └────────────┘   └──────────────┘   └──────────────────────┘         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Component Descriptions

### 1. Presentation Layer
- **Streamlit Dashboard**: Interactive web UI for business users. 6 pages covering EDA, predictions, analytics, segmentation, and recommendations.
- **FastAPI REST API**: Programmatic interface for system integration. Supports single and batch predictions.

### 2. Prediction Engine
- **PredictionEngine class**: Unified interface that loads all model artifacts and provides `predict_single()` and `predict_batch()` methods.
- Handles raw data transformation through the complete pipeline automatically.

### 3. Intelligence Layer
- **Risk Scoring**: Threshold-based classification into High (≥70%), Medium (≥40%), Low (<40%) risk tiers.
- **K-Means Segmentation**: 4-cluster customer segmentation with business labels assigned by profiling.
- **Recommendation Engine**: Rule-based engine generating personalised retention strategies.

### 4. ML Model Layer
- Trains 5 classification models and compares them on 5 metrics.
- Selects the best model by ROC-AUC and persists it for production use.

### 5. Data Layer
- Complete preprocessing pipeline converting raw CSV to ML-ready features.
- Feature engineering adds 3 business-meaningful derived features.

### 6. Storage Layer
- Local disk for development, AWS S3 for production model storage.

---

## Data Flow

```
Raw CSV → Fix Types → Handle Missing → Drop Irrelevant → Encode Binary
    → One-Hot Encode → Scale Features → Engineer Features → Train/Test Split
    → Train 5 Models → Evaluate → Select Best → Save Artifacts
    → Risk Score → Segment → Recommend → Dashboard / API
```

---

## Technology Decisions

| Decision | Rationale |
|----------|-----------|
| **XGBoost as primary model** | Best ROC-AUC on this dataset; handles class imbalance well |
| **StandardScaler (not MinMax)** | Better for models using distance metrics (K-Means) |
| **One-hot with drop_first** | Avoids multicollinearity for Logistic Regression |
| **Stratified splits** | Preserves 73/27 class distribution in train/test |
| **ROC-AUC as primary metric** | More robust than accuracy for imbalanced classification |
| **Plotly over Matplotlib** | Interactive charts in Streamlit; dark theme support |
| **FastAPI over Flask** | Auto-generated docs, async support, Pydantic validation |
| **joblib over pickle** | Better for NumPy arrays and scikit-learn objects |
