"""Segmentation — Customer Segments & Risk Tiers
=================================================
Visualize K-Means customer segments and risk tier distributions.
Interactive scatter plots and cluster profile analysis.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import MODELS_DIR

st.set_page_config(page_title="Segmentation — Customer Intelligence", layout="wide")

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_data
def load_intelligence_report():
    try:
        return pd.read_csv(str(MODELS_DIR / "intelligence_report.csv"))
    except FileNotFoundError:
        return None


df = load_intelligence_report()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1> Customer Segmentation</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        K-Means clustering segments (Loyal, At-Risk, Inactive, Premium) and risk tier analysis
    </p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.error(
        "**Intelligence report not found!** Please run the training pipeline first:\n\n""```bash\npython train_pipeline.py\n```")
    st.stop()

st.divider()

# ── Segment & Risk KPIs ──────────────────────────────────────────────────────
st.markdown("##  Overview")

seg_counts = df["segment"].value_counts() if "segment"in df.columns else pd.Series()
risk_counts = df["risk_tier"].value_counts() if "risk_tier"in df.columns else pd.Series()

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

segment_colors = {"Loyal": "#22c55e", "At-Risk": "#ef4444", "Inactive": "#f59e0b", "Premium": "#8b5cf6"}
segment_icons = {"Loyal": "", "At-Risk": "", "Inactive": "", "Premium": ""}

for i, (seg, count) in enumerate(seg_counts.items()):
    with [kpi_col1, kpi_col2, kpi_col3, kpi_col4][i % 4]:
        icon = segment_icons.get(seg, "")
        color = segment_colors.get(seg, "#71717a")
        pct = count / len(df) * 100
        st.markdown(f"""<div class="kpi-card">
            <div style="font-size: 1.5rem;">{icon}</div>
            <div class="kpi-label">{seg}</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: {color}; color: {color};">
                {count:,}
            </div>
            <div style="color: #71717a; font-size: 0.8rem;">{pct:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Distribution",
    "Scatter Analysis",
    "Cluster Profiles",
    "Risk Analysis",
])

# ── Tab 1: Distribution ──────────────────────────────────────────────────────
with tab1:
    dist_col1, dist_col2 = st.columns(2)

    with dist_col1:
        if "segment"in df.columns:
            fig_seg = go.Figure(data=[
                go.Pie(
                    labels=seg_counts.index,
                    values=seg_counts.values,
                    marker=dict(colors=[segment_colors.get(s, "#71717a") for s in seg_counts.index]),
                    hole=0.45,
                    textinfo="percent+label+value",
                    textfont=dict(size=13),
                )
            ])
            fig_seg.update_layout(
                title="Customer Segments",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=400,
                showlegend=False,
            )
            st.plotly_chart(fig_seg, use_container_width=True)

    with dist_col2:
        if "risk_tier"in df.columns:
            risk_colors = {"High Risk": "#ef4444", "Medium Risk": "#f59e0b", "Low Risk": "#22c55e"}
            fig_risk = go.Figure(data=[
                go.Bar(
                    x=risk_counts.index,
                    y=risk_counts.values,
                    marker=dict(color=[risk_colors.get(r, "#71717a") for r in risk_counts.index]),
                    text=[f"{v:,}<br>({v / len(df) * 100:.1f}%)"for v in risk_counts.values],
                    textposition="auto",
                    textfont=dict(size=12),
                )
            ])
            fig_risk.update_layout(
                title="Risk Tier Distribution",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                xaxis_title="Risk Tier",
                yaxis_title="Number of Customers",
            )
            st.plotly_chart(fig_risk, use_container_width=True)

# ── Tab 2: Scatter Analysis ──────────────────────────────────────────────────
with tab2:
    st.markdown("### Interactive Scatter Plot — Customer Segments")

    scatter_cols_available = [c for c in ["tenure", "MonthlyCharges", "TotalCharges",
                                          "customer_value", "churn_probability", "service_count"]
                              if c in df.columns]

    if len(scatter_cols_available) >= 2:
        sc_col1, sc_col2, sc_col3 = st.columns(3)
        with sc_col1:
            x_axis = st.selectbox("X Axis", scatter_cols_available, index=0)
        with sc_col2:
            y_default = min(1, len(scatter_cols_available) - 1)
            y_axis = st.selectbox("Y Axis", scatter_cols_available, index=y_default)
        with sc_col3:
            color_by = st.selectbox("Color by", ["segment", "risk_tier", "churn_prediction"],
                                    index=0)

        color_map = segment_colors if color_by == "segment"else {
            "High Risk": "#ef4444", "Medium Risk": "#f59e0b", "Low Risk": "#22c55e",
            0: "#22c55e", 1: "#ef4444", "0": "#22c55e", "1": "#ef4444",
        }

        if color_by in df.columns:
            fig_scatter = px.scatter(
                df, x=x_axis, y=y_axis,
                color=color_by,
                color_discrete_map=color_map,
                opacity=0.6,
                hover_data=["churn_probability", "risk_tier"] if "churn_probability"in df.columns else None,
            )
            fig_scatter.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=500,
                title=f"{x_axis} vs {y_axis} — Colored by {color_by}",
            )
            fig_scatter.update_traces(marker=dict(size=5))
            st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("Not enough numerical columns available for scatter plot.")

# ── Tab 3: Cluster Profiles ──────────────────────────────────────────────────
with tab3:
    st.markdown("### Cluster Profile Summary")

    if "segment"in df.columns:
        profile_cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges",
                                     "service_count", "customer_value", "churn_probability"]
                        if c in df.columns]

        if profile_cols:
            cluster_profile = df.groupby("segment")[profile_cols].agg(["mean", "median", "std"]).round(3)
            cluster_profile.columns = [f"{col}_{stat}"for col, stat in cluster_profile.columns]
            st.dataframe(cluster_profile, use_container_width=True)

            # Radar chart for segment comparison
            st.markdown("### Segment Comparison Radar Chart")

            means = df.groupby("segment")[profile_cols].mean()

            # Normalize to 0-1 range for radar chart
            means_norm = (means - means.min()) / (means.max() - means.min() + 1e-10)

            fig_radar = go.Figure()
            for seg in means_norm.index:
                fig_radar.add_trace(go.Scatterpolar(
                    r=means_norm.loc[seg].values.tolist() + [means_norm.loc[seg].values[0]],
                    theta=profile_cols + [profile_cols[0]],
                    fill="toself",
                    name=seg,
                    line=dict(color=segment_colors.get(seg, "#71717a")),
                    opacity=0.6,
                ))

            fig_radar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=500,
                title="Segment Comparison (Normalised)",
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 1]),
                ),
                showlegend=True,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

    else:
        st.info("Segment data not available.")

# ── Tab 4: Risk Analysis ─────────────────────────────────────────────────────
with tab4:
    st.markdown("### Risk Tier Deep Dive")

    if "risk_tier"in df.columns and "churn_probability"in df.columns:
        # Probability distribution by risk tier
        fig_dist = go.Figure()
        risk_order = ["Low Risk", "Medium Risk", "High Risk"]
        risk_colors_list = ["#22c55e", "#f59e0b", "#ef4444"]

        for tier, color in zip(risk_order, risk_colors_list):
            tier_data = df[df["risk_tier"] == tier]["churn_probability"]
            if len(tier_data) > 0:
                fig_dist.add_trace(go.Histogram(
                    x=tier_data, name=tier,
                    marker_color=color, opacity=0.7,
                    nbinsx=20,
                ))

        fig_dist.update_layout(
            title="Churn Probability Distribution by Risk Tier",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            barmode="overlay",
            xaxis_title="Churn Probability",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        # Risk tier statistics
        st.markdown("### Risk Tier Statistics")
        risk_stats = df.groupby("risk_tier").agg(
            Count=("risk_tier", "count"),
            Avg_Churn_Prob=("churn_probability", "mean"),
            Avg_Tenure=("tenure", "mean") if "tenure"in df.columns else ("risk_tier", "count"),
            Avg_Monthly=("MonthlyCharges", "mean") if "MonthlyCharges"in df.columns else ("risk_tier", "count"),
        ).round(3)

        st.dataframe(risk_stats, use_container_width=True)

        # Segment vs Risk heatmap
        if "segment"in df.columns:
            st.markdown("### Segment × Risk Tier Cross-Tabulation")
            cross_tab = pd.crosstab(df["segment"], df["risk_tier"], margins=True)
            st.dataframe(cross_tab, use_container_width=True)
    else:
        st.info("Risk tier data not available.")
