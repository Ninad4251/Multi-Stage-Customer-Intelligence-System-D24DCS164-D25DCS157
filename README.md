#  Multi-Stage Customer Intelligence System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![AWS](https://img.shields.io/badge/AWS-EC2%20%7C%20S3-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-026CB5)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **End-to-end Machine Learning pipeline** for customer churn prediction, risk scoring, customer segmentation, and personalised retention recommendations — deployed on AWS with an interactive Streamlit dashboard and FastAPI REST API.

---

##  Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Model Performance](#-model-performance)
- [API Documentation](#-api-documentation)
- [AWS Deployment](#-aws-deployment)
- [Screenshots](#-screenshots)
- [Authors](#-authors)
- [License](#-license)

---

##  Overview

Customer churn — when a customer stops using a service — is one of the most expensive problems in subscription-based industries. **Acquiring a new customer costs 5–7× more than retaining an existing one.**

This system provides a complete, production-ready solution:

| Output | Description |
|--------|-------------|
| **Churn Label** | Will this customer leave? (Yes / No) |
| **Churn Probability** | How likely are they to churn? (0–100%) |
| **Risk Score** | Low / Medium / High risk tier |
| **Customer Segment** | Loyal / At-Risk / Inactive / Premium |
| **Retention Recommendation** | Personalised action for each customer |

**Dataset:** IBM Telco Customer Churn — 7,043 customers × 21 features

---

##  Features

###  Machine Learning Pipeline
- **5 Classification Models**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost
- **Feature Engineering**: 3 business-meaningful derived features (charges_per_month, customer_value, service_count)
- **Feature Selection**: Random Forest importance ranking
- **Class Imbalance Handling**: Stratified splits, ROC-AUC optimisation
- **Cross-Validation**: 5-fold stratified CV for stability assessment

###  Customer Intelligence Layer
- **Risk Scoring**: Automatic High/Medium/Low tier assignment
- **K-Means Segmentation**: 4 customer segments (Loyal, At-Risk, Inactive, Premium)
- **Retention Engine**: Rule-based personalised recommendations

###  Streamlit Dashboard (6 Pages)
- ** Dashboard**: KPI metrics, EDA visualisations, correlation analysis
- ** Predict**: Manual single-customer prediction with probability gauge
- ** Batch Upload**: CSV upload → bulk predictions with downloadable results
- ** Analytics**: Model comparison, ROC curves, confusion matrices, feature importance
- ** Segmentation**: Cluster profiles, radar charts, scatter plots
- ** Recommendations**: Filterable retention strategies with export

###  Production Features
- **FastAPI REST API**: 4 endpoints for programmatic access
- **AWS Integration**: EC2 deployment + S3 model storage
- **Docker Support**: Containerised deployment
- **Logging**: Structured logging to file and console
- **Testing**: Unit tests for preprocessing, models, and API

---

##  Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MULTI-STAGE CUSTOMER INTELLIGENCE                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐    │
│  │ Raw CSV  │──│ Preprocess│──│ Feature  │──│ Model Train  │    │
│  │ Dataset  │   │ Pipeline │   │ Engineer │   │ (5 Models)   │    │
│  └──────────┘   └──────────┘   └──────────┘   └──────┬───────┘    │
│                                                       │             │
│  ┌──────────────────────────────────────────────────┐ │             │
│  │              Intelligence Layer                   │┘             │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │              │
│  │  │   Risk   │  │  K-Means │  │  Retention    │  │              │
│  │  │ Scoring  │  │ Segments │  │ Recommender   │  │              │
│  │  └──────────┘  └──────────┘  └───────────────┘  │              │
│  └──────────────────────────────────────────────────┘              │
│                         │                                           │
│     ┌──────────────────┼────────────────────┐                      │
│     ▼                  ▼                    ▼                       │
│  ┌──────────┐   ┌──────────┐        ┌──────────┐                  │
│  │ Streamlit│   │ FastAPI  │        │  AWS S3  │                  │
│  │Dashboard │   │  REST    │        │ Storage  │                  │
│  │ (6 pages)│   │   API    │        │          │                  │
│  └──────────┘   └──────────┘        └──────────┘                  │
│       :8501          :8000                                          │
└─────────────────────────────────────────────────────────────────────┘
```

---

##  Tech Stack

| Layer | Technology |
|-------|-----------|
| **Language** | Python 3.11+ |
| **Data Processing** | Pandas, NumPy |
| **ML Modelling** | Scikit-learn, XGBoost |
| **Visualisation** | Plotly, Matplotlib, Seaborn |
| **Dashboard** | Streamlit |
| **REST API** | FastAPI, Uvicorn |
| **Cloud** | AWS EC2, S3, boto3 |
| **Containerisation** | Docker, Docker Compose |
| **Testing** | Pytest, HTTPx |

---

##  Installation

### Prerequisites
- Python 3.11 or higher
- pip (Python package manager)

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-intelligence.git
cd customer-intelligence

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the models
python train_pipeline.py

# 5. Launch the dashboard
streamlit run streamlit_app/app.py
```

The dashboard will open at **http://localhost:8501**

### Start the API (optional)

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs at **http://localhost:8000/docs**

---

##  Usage

### Training Pipeline
```bash
python train_pipeline.py
```
Trains all 5 models, evaluates, selects the best by ROC-AUC, and saves artifacts to `models/`.

### Streamlit Dashboard
```bash
streamlit run streamlit_app/app.py
```

### FastAPI REST API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Test single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json"\
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":24,...}'```

### Docker
```bash
docker-compose up --build
```

### Run Tests
```bash
python -m pytest tests/ -v
```

---

##  Project Structure

```
customer-intelligence/
├── Dataset/                          # Raw dataset
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/                              # Core ML modules
│   ├── __init__.py
│   ├── utils.py                      # Constants, logging, helpers
│   ├── data_preprocessing.py         # Data cleaning pipeline
│   ├── feature_engineering.py        # Feature creation & selection
│   ├── model_training.py             # Train 5 models
│   ├── model_evaluation.py           # Metrics & evaluation
│   ├── customer_intelligence.py      # Risk scoring, segmentation, recommendations
│   └── prediction_engine.py          # Unified prediction interface
├── models/                           # Saved model artifacts (auto-generated)
├── streamlit_app/                    # Streamlit dashboard
│   ├── app.py                        # Main entry point
│   ├── assets/style.css              # Custom dark theme
│   └── pages/                        # 6 dashboard pages
├── api/                              # FastAPI REST API
│   ├── main.py                       # API endpoints
│   └── schemas.py                    # Pydantic models
├── aws/                              # AWS deployment
│   ├── s3_utils.py                   # S3 operations
│   ├── deploy.sh                     # EC2 deployment script
│   └── ec2_setup.md                  # Setup guide
├── tests/                            # Unit tests
├── train_pipeline.py                 # One-command training
├── requirements.txt                  # Dependencies
├── Dockerfile                        # Container build
├── docker-compose.yml                # Service orchestration
├── .env.example                      # Environment template
├── README.md                         # This file
├── ARCHITECTURE.md                   # System architecture
├── API_DOCS.md                       # API documentation
└── DEPLOYMENT.md                     # Deployment guide
```

---

##  Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | ~0.80 | ~0.65 | ~0.55 | ~0.59 | ~0.84 |
| Decision Tree | ~0.73 | ~0.48 | ~0.57 | ~0.52 | ~0.65 |
| Random Forest | ~0.79 | ~0.63 | ~0.48 | ~0.55 | ~0.83 |
| Gradient Boosting | ~0.80 | ~0.65 | ~0.53 | ~0.58 | ~0.84 |
| **XGBoost** | **~0.80** | **~0.65** | **~0.53** | **~0.58** | **~0.85** |

> *Exact values will be populated after running `train_pipeline.py`*

---

##  API Documentation

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Single customer prediction |
| `/predict/batch` | POST | Batch CSV upload prediction |
| `/model/info` | GET | Model metadata |

See [API_DOCS.md](API_DOCS.md) for detailed documentation with examples.

---

##  AWS Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) and [aws/ec2_setup.md](aws/ec2_setup.md) for step-by-step guides.

Quick deploy:
```bash
export EC2_HOST=<your-ec2-ip>
export EC2_KEY=~/.ssh/your-key.pem
bash aws/deploy.sh
```

---

##  Authors

- **Ninad Joshi** 
- **Rajvi Thacker**

*Internship Project — 9Series Solutions*

---

##  License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Built with  using Python, Scikit-learn, XGBoost, Streamlit, FastAPI & AWS</strong>
</p>
