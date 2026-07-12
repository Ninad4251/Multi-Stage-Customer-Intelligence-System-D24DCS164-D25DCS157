"""Predict — Single Customer Churn Prediction
===============================================
Manual input form for predicting churn for a single customer.
Shows churn probability, risk tier, segment, and retention recommendation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import CATEGORICAL_OPTIONS, NUMERICAL_RANGES, BEST_MODEL_PATH
from src.prediction_engine import PredictionEngine

st.set_page_config(page_title="Predict — Customer Intelligence", layout="wide")

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Load Prediction Engine ───────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    try:
        return PredictionEngine()
    except Exception as e:
        return None


engine = get_engine()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1> Single Customer Prediction</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        Enter customer details to predict churn probability, risk tier & get retention recommendations
    </p>
</div>
""", unsafe_allow_html=True)

if engine is None:
    st.error(
        "**Model not found!** Please run the training pipeline first:\n\n""```bash\npython train_pipeline.py\n```")
    st.stop()

st.divider()

# ── Input Form ────────────────────────────────────────────────────────────────
st.markdown("###  Customer Details")

col_form1, col_form2, col_form3 = st.columns(3)

with col_form1:
    st.markdown("#### Personal Info")
    gender = st.selectbox("Gender", CATEGORICAL_OPTIONS["gender"], key="pred_gender")
    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes"if x else "No", key="pred_senior")
    partner = st.selectbox("Partner", CATEGORICAL_OPTIONS["Partner"], key="pred_partner")
    dependents = st.selectbox("Dependents", CATEGORICAL_OPTIONS["Dependents"], key="pred_dependents")
    tenure = st.slider(
        "Tenure (months)", 
        min_value=NUMERICAL_RANGES["tenure"]["min"],
        max_value=NUMERICAL_RANGES["tenure"]["max"],
        value=NUMERICAL_RANGES["tenure"]["default"],
        key="pred_tenure",
    )

with col_form2:
    st.markdown("#### Services")
    phone_service = st.selectbox("Phone Service", CATEGORICAL_OPTIONS["PhoneService"], key="pred_phone")
    multiple_lines = st.selectbox("Multiple Lines", CATEGORICAL_OPTIONS["MultipleLines"], key="pred_multi")
    internet_service = st.selectbox("Internet Service", CATEGORICAL_OPTIONS["InternetService"], key="pred_internet")
    online_security = st.selectbox("Online Security", CATEGORICAL_OPTIONS["OnlineSecurity"], key="pred_security")
    online_backup = st.selectbox("Online Backup", CATEGORICAL_OPTIONS["OnlineBackup"], key="pred_backup")
    device_protection = st.selectbox("Device Protection", CATEGORICAL_OPTIONS["DeviceProtection"], key="pred_device")
    tech_support = st.selectbox("Tech Support", CATEGORICAL_OPTIONS["TechSupport"], key="pred_tech")
    streaming_tv = st.selectbox("Streaming TV", CATEGORICAL_OPTIONS["StreamingTV"], key="pred_tv")
    streaming_movies = st.selectbox("Streaming Movies", CATEGORICAL_OPTIONS["StreamingMovies"], key="pred_movies")

with col_form3:
    st.markdown("#### Account Info")
    contract = st.selectbox("Contract", CATEGORICAL_OPTIONS["Contract"], key="pred_contract")
    paperless = st.selectbox("Paperless Billing", CATEGORICAL_OPTIONS["PaperlessBilling"], key="pred_paperless")
    payment = st.selectbox("Payment Method", CATEGORICAL_OPTIONS["PaymentMethod"], key="pred_payment")
    monthly_charges = st.slider(
        "Monthly Charges ($)",
        min_value=NUMERICAL_RANGES["MonthlyCharges"]["min"],
        max_value=NUMERICAL_RANGES["MonthlyCharges"]["max"],
        value=NUMERICAL_RANGES["MonthlyCharges"]["default"],
        step=NUMERICAL_RANGES["MonthlyCharges"]["step"],
        key="pred_monthly",
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=NUMERICAL_RANGES["TotalCharges"]["min"],
        max_value=NUMERICAL_RANGES["TotalCharges"]["max"],
        value=float(monthly_charges * tenure) if tenure > 0 else NUMERICAL_RANGES["TotalCharges"]["default"],
        step=NUMERICAL_RANGES["TotalCharges"]["step"],
        key="pred_total",
    )

st.divider()

# ── Predict Button ────────────────────────────────────────────────────────────
col_btn, col_empty = st.columns([1, 3])
with col_btn:
    predict_clicked = st.button("Predict Churn", use_container_width=True, type="primary")

if predict_clicked:
    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    with st.spinner("Running prediction..."):
        try:
            result = engine.predict_single(customer_data)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    st.divider()
    st.markdown("##  Prediction Results")

    # ── Results Row ───────────────────────────────────────────────────────────
    res_col1, res_col2, res_col3, res_col4 = st.columns(4)

    # Churn Prediction
    with res_col1:
        churn_label = result["churn_label"]
        churn_color = "#ef4444" if churn_label == "Yes" else "#22c55e"
    st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">CHURN PREDICTION</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: {churn_color}; color: {churn_color};">
                {churn_label}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Churn Probability
    with res_col2:
        prob = result["churn_probability"]
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">CHURN PROBABILITY</div>
            <div class="kpi-value">{prob * 100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # Risk Tier
    with res_col3:
        risk = result["risk_tier"]
        risk_class = "risk-high"if "High"in risk else ("risk-medium"if "Medium"in risk else "risk-low")
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">RISK TIER</div>
            <div style="margin-top: 0.5rem;">
                <span class="{risk_class}">{risk}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Customer Segment
    with res_col4:
        segment = result["segment"]
        seg_class = f"segment-{segment.lower().replace('-', '-')}"
    st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">CUSTOMER SEGMENT</div>
            <div class="kpi-value {seg_class}"style="font-size: 1.3rem; background: none; -webkit-text-fill-color: unset;">
                {segment}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Probability Gauge ─────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)

    gauge_col, rec_col = st.columns([1, 1])

    with gauge_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            title={"text": "Churn Probability Score", "font": {"size": 16, "color": "#fafafa"}},
            number={"suffix": "%", "font": {"size": 32, "color": "#fafafa"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#71717a"},
                "bar": {"color": churn_color},
                "bgcolor": "rgba(26, 29, 41, 0.85)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(34, 197, 94, 0.15)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#fafafa", "width": 2},
                    "thickness": 0.8,
                    "value": prob * 100,
                },
            },
        ))
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(t=60, b=20, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    # ── Retention Recommendation ──────────────────────────────────────────────
    with rec_col:
        st.markdown("###  Retention Recommendation")
        rec = result["recommendation"]

        border_color = "#ef4444" if ""in rec else ("#f59e0b"if ""in rec else "#22c55e")

        st.markdown(f"""<div style="background: rgba(26, 29, 41, 0.85); border-left: 4px solid {border_color};
                    border-radius: 12px; padding: 1.5rem; margin-top: 0.5rem;">
            <p style="color: #fafafa; font-size: 1rem; line-height: 1.6; margin: 0;">
                {rec}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Customer summary
        st.markdown(f"""<div style="background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.2);
                    border-radius: 12px; padding: 1rem;">
            <p style="color: #a1a1aa; font-size: 0.85rem; margin: 0;">
                <strong style="color: #3b82f6;">Customer Profile Summary</strong><br>
                Contract: <strong>{contract}</strong> · 
                Tenure: <strong>{tenure} months</strong><br>
                Monthly: <strong>${monthly_charges}</strong> · 
                Internet: <strong>{internet_service}</strong><br>
                Payment: <strong>{payment}</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)
