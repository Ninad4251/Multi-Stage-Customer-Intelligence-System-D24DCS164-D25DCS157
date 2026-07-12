"""Analytics — Model Performance & Feature Importance
======================================================
Model comparison, ROC curves, confusion matrix, feature importance,
and cross-validation results.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import MODELS_DIR, DATASET_PATH, TARGET_COL
from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import create_engineered_features
from src.model_training import split_data, get_models
from src.model_evaluation import (
    get_confusion_matrix,
    get_roc_curve_data,
    get_classification_report_dict,
)

st.set_page_config(page_title="Analytics — Customer Intelligence", layout="wide")

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Load Saved Results ────────────────────────────────────────────────────────
@st.cache_data
def load_training_results():
    try:
        return joblib.load(str(MODELS_DIR / "training_results.pkl"))
    except FileNotFoundError:
        return None


@st.cache_data
def load_feature_importance():
    try:
        return pd.read_csv(str(MODELS_DIR / "best_model_importance.csv"))
    except FileNotFoundError:
        try:
            return pd.read_csv(str(MODELS_DIR / "feature_importance.csv"))
        except FileNotFoundError:
            return None


@st.cache_data
def load_cv_scores():
    try:
        return joblib.load(str(MODELS_DIR / "cv_scores.pkl"))
    except FileNotFoundError:
        return None


@st.cache_data
def load_intelligence_report():
    try:
        return pd.read_csv(str(MODELS_DIR / "intelligence_report.csv"))
    except FileNotFoundError:
        return None


results = load_training_results()
importance_df = load_feature_importance()
cv_scores = load_cv_scores()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1> Model Analytics</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        Model performance comparison, evaluation metrics, feature importance & cross-validation
    </p>
</div>
""", unsafe_allow_html=True)

if results is None:
    st.error(
        "**Training results not found!** Please run the training pipeline first:\n\n""```bash\npython train_pipeline.py\n```")
    st.stop()

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Model Comparison",
    "Best Model Details",
    "Feature Importance",
    "Cross-Validation",
])

# ── Tab 1: Model Comparison ──────────────────────────────────────────────────
with tab1:
    st.markdown("### Model Performance Comparison")

    # Build comparison table
    metrics_list = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    comp_data = {}
    for name, r in results.items():
        comp_data[name] = {m: r.get(m, 0) for m in metrics_list}

    comp_df = pd.DataFrame(comp_data).T
    comp_df.index.name = "Model"
    comp_df = comp_df.sort_values("roc_auc", ascending=False)

    # Highlight best model
    best_model_name = comp_df.index[0]
    best_auc = comp_df.iloc[0]["roc_auc"]

    st.markdown(f"""<div style="background: rgba(34, 197, 94, 0.08); border: 1px solid rgba(34, 197, 94, 0.2);
                border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
        <p style="color: #fafafa; margin: 0;">
             <strong>Best Model:</strong> <span style="color: #22c55e;">{best_model_name}</span>
            — ROC-AUC: <strong>{best_auc:.4f}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Format as percentage
    st.dataframe(
        comp_df.style.format("{:.4f}").highlight_max(axis=0, color="rgba(34, 197, 94, 0.3)"),
        use_container_width=True,
    )

    # Metric comparison bar charts
    st.markdown("### Metric Comparison Across Models")

    fig_comp = make_subplots(
        rows=1, cols=5,
        subplot_titles=[m.replace("_", "").title() for m in metrics_list],
    )

    colors_map = {
        "Logistic Regression": "#3b82f6",
        "Decision Tree": "#ef4444",
        "Random Forest": "#22c55e",
        "Gradient Boosting": "#8b5cf6",
        "XGBoost": "#f59e0b",
    }

    for i, metric in enumerate(metrics_list, 1):
        vals = comp_df[metric].sort_values(ascending=True)
        bar_colors = [colors_map.get(n, "#71717a") for n in vals.index]

        fig_comp.add_trace(
            go.Bar(
                y=vals.index,
                x=vals.values,
                orientation="h",
                marker_color=bar_colors,
                showlegend=False,
                text=[f"{v:.3f}"for v in vals.values],
                textposition="auto",
                textfont=dict(size=10),
            ),
            row=1, col=i,
        )
        fig_comp.update_xaxes(range=[0.5, 1.0], row=1, col=i)

    fig_comp.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(t=50, b=20),
    )
    st.plotly_chart(fig_comp, use_container_width=True)


# ── Tab 2: Best Model Details ─────────────────────────────────────────────────
with tab2:
    st.markdown(f"###  {best_model_name} — Detailed Evaluation")

    # Try to load and recompute confusion matrix from intelligence report
    intel_df = load_intelligence_report()

    if intel_df is not None and "Churn"in intel_df.columns and "churn_prediction"in intel_df.columns:
        y_true = intel_df["Churn"]
        y_pred = intel_df["churn_prediction"]

        # Confusion Matrix
        cm = get_confusion_matrix(y_true, y_pred)

        cm_col1, cm_col2 = st.columns(2)

        with cm_col1:
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=["No Churn", "Churn"],
                y=["No Churn", "Churn"],
                text=cm,
                texttemplate="%{text}",
                textfont=dict(size=18),
                colorscale="Blues",
                showscale=False,
            ))
            fig_cm.update_layout(
                title="Confusion Matrix",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=350,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with cm_col2:
            cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
            fig_cm_norm = go.Figure(data=go.Heatmap(
                z=cm_norm,
                x=["No Churn", "Churn"],
                y=["No Churn", "Churn"],
                text=[[f"{v:.1%}"for v in row] for row in cm_norm],
                texttemplate="%{text}",
                textfont=dict(size=18),
                colorscale="Greens",
                showscale=False,
            ))
            fig_cm_norm.update_layout(
                title="Normalised Confusion Matrix",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=350,
            )
            st.plotly_chart(fig_cm_norm, use_container_width=True)

        # Classification Report
        st.markdown("### Classification Report")
        report = get_classification_report_dict(y_true, y_pred)
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)
    else:
        st.info("Intelligence report not found. Run the training pipeline to generate detailed evaluation data.")

        # Show metrics from saved results
        st.markdown("### Saved Metrics")
        best_metrics = results.get(best_model_name, {})
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        m_col1.metric("Accuracy", f"{best_metrics.get('accuracy', 0):.4f}")
        m_col2.metric("Precision", f"{best_metrics.get('precision', 0):.4f}")
        m_col3.metric("Recall", f"{best_metrics.get('recall', 0):.4f}")
        m_col4.metric("F1 Score", f"{best_metrics.get('f1', 0):.4f}")
        m_col5.metric("ROC-AUC", f"{best_metrics.get('roc_auc', 0):.4f}")


# ── Tab 3: Feature Importance ─────────────────────────────────────────────────
with tab3:
    st.markdown("###  Top Features by Importance")

    if importance_df is not None and len(importance_df) > 0:
        top_n = st.slider("Number of top features to show", 5, min(30, len(importance_df)), 15)
        top_features = importance_df.head(top_n).sort_values("Importance", ascending=True)

        fig_imp = go.Figure(data=[
            go.Bar(
                y=top_features["Feature"],
                x=top_features["Importance"],
                orientation="h",
                marker=dict(
                    color=top_features["Importance"],
                    colorscale="Viridis",
                    line=dict(width=0),
                ),
                text=[f"{v:.4f}"for v in top_features["Importance"]],
                textposition="auto",
                textfont=dict(size=11),
            )
        ])
        fig_imp.update_layout(
            title=f"Top {top_n} Feature Importances ({best_model_name})",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=max(400, top_n * 28),
            xaxis_title="Importance Score",
            margin=dict(l=200),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        # Feature importance table
        with st.expander("Full Feature Importance Table"):
            st.dataframe(importance_df.style.format({"Importance": "{:.6f}"}), use_container_width=True)
    else:
        st.info("Feature importance data not found. Run the training pipeline first.")


# ── Tab 4: Cross-Validation ───────────────────────────────────────────────────
with tab4:
    st.markdown(f"###  5-Fold Stratified Cross-Validation — {best_model_name}")

    if cv_scores is not None:
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        cv_col1, cv_col2, cv_col3 = st.columns(3)
        cv_col1.metric("Mean ROC-AUC", f"{cv_mean:.4f}")
        cv_col2.metric("Std Deviation", f"±{cv_std:.4f}")
        cv_col3.metric(
            "Stability",
            "Stable"if cv_std < 0.02 else "Variable",
        )

        # CV Scores Chart
        fig_cv = go.Figure()

        fig_cv.add_trace(go.Bar(
            x=[f"Fold {i}"for i in range(1, len(cv_scores) + 1)],
            y=cv_scores,
            marker_color=["#3b82f6"if s >= cv_mean else "#ef4444"for s in cv_scores],
            text=[f"{s:.4f}"for s in cv_scores],
            textposition="auto",
            textfont=dict(size=13),
        ))

        fig_cv.add_hline(
            y=cv_mean, line_dash="dash", line_color="#22c55e",
            annotation_text=f"Mean: {cv_mean:.4f}",
        )

        fig_cv.update_layout(
            title="Cross-Validation ROC-AUC Scores",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=350,
            yaxis_title="ROC-AUC Score",
            yaxis_range=[min(cv_scores) - 0.02, max(cv_scores) + 0.02],
        )
        st.plotly_chart(fig_cv, use_container_width=True)

        # Fold details table
        cv_df = pd.DataFrame({
            "Fold": [f"Fold {i}"for i in range(1, len(cv_scores) + 1)],
            "ROC-AUC": cv_scores,
            "Deviation from Mean": cv_scores - cv_mean,
        })
        st.dataframe(cv_df.style.format({"ROC-AUC": "{:.4f}", "Deviation from Mean": "{:+.4f}"}),
                     use_container_width=True)
    else:
        st.info("Cross-validation scores not found. Run the training pipeline first.")
