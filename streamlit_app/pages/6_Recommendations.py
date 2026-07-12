"""Recommendations — Retention Strategy Engine
================================================
View personalised retention recommendations by risk tier and segment.
Filter, analyse, and export retention strategies.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import MODELS_DIR

st.set_page_config(page_title="Recommendations — Customer Intelligence", layout="wide")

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
    <h1> Retention Recommendations</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        Personalised retention strategies based on churn risk, customer segment & behaviour
    </p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.error(
        "**Intelligence report not found!** Please run the training pipeline first:\n\n""```bash\npython train_pipeline.py\n```")
    st.stop()

st.divider()

# ── Recommendation Summary KPIs ──────────────────────────────────────────────
st.markdown("##  Retention Strategy Overview")

if "recommendation"in df.columns:
    # Categorise by urgency
    urgent = df["recommendation"].str.contains("", na=False).sum()
    medium = df["recommendation"].str.contains("", na=False).sum()
    nurture = df["recommendation"].str.contains("", na=False).sum()
    reengage = df["recommendation"].str.contains("", na=False).sum()

    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

    with kpi_col1:
        st.markdown(f"""<div class="kpi-card"style="border-top: 3px solid #ef4444;">
            <div class="kpi-label"> URGENT ACTION</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: #ef4444;">
                {urgent:,}
            </div>
            <div style="color: #71717a; font-size: 0.8rem;">25% discount + account manager</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col2:
        st.markdown(f"""<div class="kpi-card"style="border-top: 3px solid #f59e0b;">
            <div class="kpi-label"> RETENTION OFFER</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: #f59e0b;">
                {medium:,}
            </div>
            <div style="color: #71717a; font-size: 0.8rem;">Service upgrade / loyalty rewards</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col3:
        st.markdown(f"""<div class="kpi-card"style="border-top: 3px solid #22c55e;">
            <div class="kpi-label"> NURTURE</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: #22c55e;">
                {nurture:,}
            </div>
            <div style="color: #71717a; font-size: 0.8rem;">VIP programme / upsell</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col4:
        st.markdown(f"""<div class="kpi-card"style="border-top: 3px solid #3b82f6;">
            <div class="kpi-label"> RE-ENGAGE</div>
            <div class="kpi-value"style="background: none; -webkit-text-fill-color: #3b82f6;">
                {reengage:,}
            </div>
            <div style="color: #71717a; font-size: 0.8rem;">Re-engagement campaign</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── Filters ───────────────────────────────────────────────────────────────────
st.markdown("##  Filter & Explore")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    risk_filter = st.multiselect(
        "Risk Tier",
        ["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk", "Low Risk"],
        key="rec_risk_filter",
    )

with filter_col2:
    if "segment"in df.columns:
        seg_options = sorted(df["segment"].unique().tolist())
        seg_filter = st.multiselect("Segment", seg_options, default=seg_options, key="rec_seg_filter")
    else:
        seg_filter = None

with filter_col3:
    urgency_filter = st.multiselect(
        "Urgency Level",
        ["Urgent", "Retention", "Nurture", "Re-engage"],
        default=["Urgent", "Retention", "Nurture", "Re-engage"],
        key="rec_urgency_filter",
    )

# Apply filters
df_filtered = df.copy()

if "risk_tier"in df_filtered.columns:
    df_filtered = df_filtered[df_filtered["risk_tier"].isin(risk_filter)]

if seg_filter and "segment"in df_filtered.columns:
    df_filtered = df_filtered[df_filtered["segment"].isin(seg_filter)]

# Urgency filter
if "recommendation"in df_filtered.columns:
    urgency_map = {
        "Urgent": "",
        "Retention": "",
        "Nurture": "",
        "Re-engage": "",
    }
    selected_icons = [urgency_map[u] for u in urgency_filter]
    df_filtered = df_filtered[
        df_filtered["recommendation"].apply(
            lambda r: any(icon in str(r) for icon in selected_icons)
        )
    ]

st.caption(f"Showing {len(df_filtered):,} of {len(df):,} customers")

# ── Recommendation Distribution Chart ─────────────────────────────────────────
if "recommendation"in df_filtered.columns:
    rec_counts = df_filtered["recommendation"].value_counts()

    fig_rec = go.Figure(data=[
        go.Bar(
            y=rec_counts.index[::-1],
            x=rec_counts.values[::-1],
            orientation="h",
            marker=dict(
                color=["#ef4444" if ""in r else "#f59e0b"if ""in r
                       else "#22c55e"if ""in r else "#3b82f6"for r in rec_counts.index[::-1]],
            ),
            text=rec_counts.values[::-1],
            textposition="auto",
            textfont=dict(size=11),
        )
    ])
    fig_rec.update_layout(
        title="Recommendation Distribution",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(300, len(rec_counts) * 50),
        xaxis_title="Number of Customers",
        margin=dict(l=350),
    )
    st.plotly_chart(fig_rec, use_container_width=True)

# ── Detailed Table ────────────────────────────────────────────────────────────
st.markdown("###  Customer Recommendations Table")

display_cols = [c for c in [
    "churn_probability", "risk_tier", "segment", "recommendation",
    "tenure", "MonthlyCharges", "Contract"if "Contract"in df_filtered.columns else None,
] if c and c in df_filtered.columns]

if display_cols:
    # Sort by churn probability descending (highest risk first)
    df_display = df_filtered[display_cols].sort_values("churn_probability", ascending=False)
    st.dataframe(df_display, use_container_width=True, height=500)
else:
    st.dataframe(df_filtered, use_container_width=True, height=500)

# ── Segment × Recommendation Heatmap ─────────────────────────────────────────
if "segment"in df_filtered.columns and "risk_tier"in df_filtered.columns:
    st.markdown("###  Segment × Risk Tier Matrix")

    cross = pd.crosstab(df_filtered["segment"], df_filtered["risk_tier"])

    fig_heat = go.Figure(data=go.Heatmap(
        z=cross.values,
        x=cross.columns,
        y=cross.index,
        text=cross.values,
        texttemplate="%{text}",
        textfont=dict(size=14),
        colorscale="YlOrRd",
        showscale=True,
    ))
    fig_heat.update_layout(
        title="Customer Count: Segment × Risk Tier",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=350,
        xaxis_title="Risk Tier",
        yaxis_title="Segment",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Export ────────────────────────────────────────────────────────────────────
st.divider()

csv_export = df_filtered.to_csv(index=False)
st.download_button(
    label="Download Filtered Recommendations CSV",
    data=csv_export,
    file_name="retention_recommendations.csv",
    mime="text/csv",
)
