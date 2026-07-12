"""Batch Upload — CSV Upload for Bulk Predictions
===================================================
Upload a CSV file with customer data for batch churn predictions.
Preview results, download enriched CSV with predictions.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction_engine import PredictionEngine
from src.utils import DATASET_PATH

st.set_page_config(page_title="Batch Upload — Customer Intelligence", layout="wide")

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    try:
        return PredictionEngine()
    except Exception:
        return None


engine = get_engine()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1> Batch Customer Prediction</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        Upload a CSV file with customer data to get batch churn predictions, risk scores & recommendations
    </p>
</div>
""", unsafe_allow_html=True)

if engine is None:
    st.error(
        "**Model not found!** Please run the training pipeline first:\n\n""```bash\npython train_pipeline.py\n```")
    st.stop()

st.divider()

# ── Download Sample CSV ──────────────────────────────────────────────────────
col_sample, col_upload = st.columns([1, 2])

with col_sample:
    st.markdown("###  Sample CSV")
    st.markdown("""<p style="color: #a1a1aa; font-size: 0.85rem;">
        Download a sample CSV to see the expected format.
        Your uploaded CSV should match this schema.
    </p>
    """, unsafe_allow_html=True)

    # Create sample data
    sample_df = pd.read_csv(str(DATASET_PATH), nrows=5)
    if "Churn"in sample_df.columns:
        sample_df = sample_df.drop(columns=["Churn"])

    csv_sample = sample_df.to_csv(index=False)
    st.download_button(
        label="Download Sample CSV",
        data=csv_sample,
        file_name="sample_customers.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown(f"""<div style="background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.2);
                border-radius: 12px; padding: 1rem; margin-top: 1rem;">
        <p style="color: #a1a1aa; font-size: 0.8rem; margin: 0;">
            <strong style="color: #3b82f6;">Expected Columns:</strong><br>
            customerID, gender, SeniorCitizen, Partner, Dependents, tenure,
            PhoneService, MultipleLines, InternetService, OnlineSecurity,
            OnlineBackup, DeviceProtection, TechSupport, StreamingTV,
            StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
            MonthlyCharges, TotalCharges
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── File Upload ───────────────────────────────────────────────────────────────
with col_upload:
    st.markdown("###  Upload Customer Data")
    uploaded_file = st.file_uploader(
        "Drop your CSV file here",
        type=["csv"],
        help="Upload a CSV file with customer data. Max recommended: 100,000 rows.",
    )

if uploaded_file is not None:
    # Read uploaded CSV
    try:
        df_uploaded = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    st.divider()
    st.markdown(f"###  Uploaded Data Preview ({len(df_uploaded):,} customers)")

    st.dataframe(df_uploaded.head(10), use_container_width=True)

    # ── Run Predictions ───────────────────────────────────────────────────────
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        run_clicked = st.button(
            "Run Batch Predictions",
            use_container_width=True,
            type="primary",
        )

    if run_clicked:
        with st.spinner(f"Predicting churn for {len(df_uploaded):,} customers..."):
            try:
                df_results = engine.predict_batch(df_uploaded)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        st.success(f"Predictions complete for {len(df_results):,} customers!")

        st.divider()

        # ── Summary KPIs ─────────────────────────────────────────────────────
        st.markdown("##  Batch Results Summary")

        total = len(df_results)
        churn_count = (df_results["churn_prediction"] == 1).sum()
        churn_rate = churn_count / total * 100

        risk_counts = df_results["risk_tier"].value_counts()
        high_risk = risk_counts.get("High Risk", 0)
        medium_risk = risk_counts.get("Medium Risk", 0)
        low_risk = risk_counts.get("Low Risk", 0)

        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        kpi_col1.metric("Total Customers", f"{total:,}")
        kpi_col2.metric("Predicted Churn", f"{churn_count:,}", f"{churn_rate:.1f}%")
        kpi_col3.metric("High Risk", f"{high_risk:,}")
        kpi_col4.metric("Medium Risk", f"{medium_risk:,}")
        kpi_col5.metric("Low Risk", f"{low_risk:,}")

        st.divider()

        # ── Visualizations ───────────────────────────────────────────────────
        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            fig_risk = go.Figure(data=[
                go.Pie(
                    labels=risk_counts.index,
                    values=risk_counts.values,
                    marker=dict(colors=["#ef4444", "#22c55e", "#f59e0b"]),
                    hole=0.45,
                    textinfo="percent+label+value",
                    textfont=dict(size=13),
                )
            ])
            fig_risk.update_layout(
                title="Risk Tier Distribution",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=350,
                showlegend=False,
            )
            st.plotly_chart(fig_risk, use_container_width=True)

        with viz_col2:
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Histogram(
                x=df_results["churn_probability"],
                nbinsx=30,
                marker=dict(color="#3b82f6", line=dict(color="white", width=0.5)),
                opacity=0.85,
            ))
            fig_prob.add_vline(x=0.5, line_dash="dash", line_color="#ef4444",
                              annotation_text="50% threshold")
            fig_prob.update_layout(
                title="Churn Probability Distribution",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=350,
                xaxis_title="Churn Probability",
                yaxis_title="Count",
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        # ── Results Table ─────────────────────────────────────────────────────
        st.markdown("###  Detailed Predictions")

        # Filter controls
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            risk_filter = st.multiselect(
                "Filter by Risk Tier",
                ["High Risk", "Medium Risk", "Low Risk"],
                default=["High Risk", "Medium Risk", "Low Risk"],
            )
        with filter_col2:
            churn_filter = st.multiselect(
                "Filter by Prediction",
                ["Yes", "No"],
                default=["Yes", "No"],
            )
        with filter_col3:
            if "segment"in df_results.columns:
                seg_options = df_results["segment"].unique().tolist()
                seg_filter = st.multiselect("Filter by Segment", seg_options, default=seg_options)
            else:
                seg_filter = None

        # Apply filters
        df_filtered = df_results[
            df_results["risk_tier"].isin(risk_filter) &
            df_results["churn_label"].isin(churn_filter)
        ]
        if seg_filter and "segment"in df_results.columns:
            df_filtered = df_filtered[df_filtered["segment"].isin(seg_filter)]

        # Display columns
        display_cols = [c for c in [
            "customerID", "gender", "tenure", "Contract", "MonthlyCharges",
            "churn_label", "churn_probability", "risk_tier", "segment", "recommendation"] if c in df_filtered.columns]

        st.dataframe(
            df_filtered[display_cols] if display_cols else df_filtered,
            use_container_width=True,
            height=400,
        )
        st.caption(f"Showing {len(df_filtered):,} of {len(df_results):,} customers")

        # ── Download Results ──────────────────────────────────────────────────
        st.divider()
        csv_results = df_results.to_csv(index=False)
        st.download_button(
            label="Download Full Results CSV",
            data=csv_results,
            file_name="churn_predictions_results.csv",
            mime="text/csv",
            use_container_width=False,
        )
