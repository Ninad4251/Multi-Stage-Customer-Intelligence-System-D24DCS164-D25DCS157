"""Dashboard — EDA & Data Exploration
======================================
Interactive visualizations of the IBM Telco Customer Churn dataset.
KPI metrics, distributions, categorical analysis, and correlation heatmaps.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import DATASET_PATH

st.set_page_config(page_title="Dashboard — Customer Intelligence", layout="wide")

# Load CSS
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(str(DATASET_PATH))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    return df


df = load_data()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1> Data Dashboard</h1>
    <p style="color: #a1a1aa; margin-top: -0.5rem;">
        Exploratory Data Analysis — IBM Telco Customer Churn Dataset
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── KPI Metrics Row ──────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

total_customers = len(df)
churn_count = (df["Churn"] == "Yes").sum()
churn_rate = churn_count / total_customers * 100
avg_tenure = df["tenure"].mean()
avg_monthly = df["MonthlyCharges"].mean()
avg_total = df["TotalCharges"].mean()

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned", f"{churn_count:,}", f"{churn_rate:.1f}%")
col3.metric("Avg Tenure", f"{avg_tenure:.0f} months")
col4.metric("Avg Monthly", f"${avg_monthly:.0f}")
col5.metric("Avg Total", f"${avg_total:,.0f}")

st.divider()

# ── Tabs for Analysis Sections ────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Churn Distribution",
    "Numerical Features",
    "Categorical Analysis",
    "Correlation Matrix",
])

# ── Tab 1: Churn Distribution ────────────────────────────────────────────────
with tab1:
    col_a, col_b = st.columns(2)

    with col_a:
        churn_counts = df["Churn"].value_counts()
        fig_bar = go.Figure(data=[
            go.Bar(
                x=churn_counts.index,
                y=churn_counts.values,
                marker=dict(
                    color=["#22c55e", "#ef4444"],
                    line=dict(width=0),
                ),
                text=churn_counts.values,
                textposition="auto",
                textfont=dict(size=14, color="white"),
            )
        ])
        fig_bar.update_layout(
            title=dict(text="Churn Count", font=dict(size=16)),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            xaxis_title="Churn Status",
            yaxis_title="Number of Customers",
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        fig_pie = go.Figure(data=[
            go.Pie(
                labels=churn_counts.index,
                values=churn_counts.values,
                marker=dict(colors=["#22c55e", "#ef4444"]),
                hole=0.45,
                textinfo="percent+label",
                textfont=dict(size=14),
            )
        ])
        fig_pie.update_layout(
            title=dict(text="Churn Proportion", font=dict(size=16)),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=400,
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.info(
        f"**Class Imbalance Detected:** {100 - churn_rate:.1f}% No Churn vs "f"{churn_rate:.1f}% Churn → We use stratified splits and ROC-AUC as primary metric.")

# ── Tab 2: Numerical Features ────────────────────────────────────────────────
with tab2:
    st.markdown("### Distribution of Numerical Features")

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    colors = ["#3b82f6", "#8b5cf6", "#f59e0b"]

    col_h1, col_h2, col_h3 = st.columns(3)

    for col, color, container in zip(num_cols, colors, [col_h1, col_h2, col_h3]):
        with container:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df[col], nbinsx=30,
                marker=dict(color=color, line=dict(color="white", width=0.5)),
                opacity=0.85,
            ))
            fig.add_vline(x=df[col].mean(), line_dash="dash", line_color="white",
                         annotation_text=f"Mean: {df[col].mean():.1f}")
            fig.update_layout(
                title=dict(text=col, font=dict(size=14)),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
                showlegend=False,
                xaxis_title=col,
                yaxis_title="Count",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Numerical Features vs Churn (Boxplots)")

    col_b1, col_b2, col_b3 = st.columns(3)

    for col, container in zip(num_cols, [col_b1, col_b2, col_b3]):
        with container:
            fig = px.box(
                df, x="Churn", y=col,
                color="Churn",
                color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"},
            )
            fig.update_layout(
                title=dict(text=f"{col} by Churn", font=dict(size=14)),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    # Key observations
    st.markdown("""<div class="rec-card">
        <strong style="color: #3b82f6;">Key Observations:</strong><br>
        <span style="color: #a1a1aa;">
        • Churning customers have significantly <strong>lower tenure</strong> (avg ~18 vs ~38 months)<br>
        • Churners pay <strong>higher monthly charges</strong> (avg ~$74 vs ~$61)<br>
        • Churners have <strong>lower total charges</strong> (due to shorter tenure)
        </span>
    </div>
    """, unsafe_allow_html=True)

# ── Tab 3: Categorical Features ──────────────────────────────────────────────
with tab3:
    st.markdown("### Categorical Features vs Churn Rate")

    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "PaperlessBilling"]

    for i in range(0, len(cat_cols), 3):
        cols = st.columns(3)
        for j, col_name in enumerate(cat_cols[i:i + 3]):
            with cols[j]:
                ct = df.groupby([col_name, "Churn"]).size().unstack(fill_value=0)
                ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=ct_pct.index, y=ct_pct.get("No", []),
                    name="No Churn", marker_color="#22c55e",
                ))
                fig.add_trace(go.Bar(
                    x=ct_pct.index, y=ct_pct.get("Yes", []),
                    name="Churn", marker_color="#ef4444",
                ))
                fig.update_layout(
                    barmode="group",
                    title=dict(text=f"{col_name} vs Churn", font=dict(size=13)),
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    showlegend=(j == 0 and i == 0),
                    yaxis_title="% of Customers",
                    xaxis_tickangle=-30,
                    legend=dict(orientation="h", y=1.15),
                    margin=dict(b=60),
                )
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("""<div class="rec-card">
        <strong style="color: #f59e0b;">Key Insights:</strong><br>
        <span style="color: #a1a1aa;">
        • <strong>Month-to-month</strong> contracts have dramatically higher churn than 1/2-year contracts<br>
        • Customers <strong>without OnlineSecurity or TechSupport</strong> churn more<br>
        • <strong>Fiber optic</strong> internet users churn more than DSL users<br>
        • <strong>Electronic check</strong> payment method has the highest churn rate
        </span>
    </div>
    """, unsafe_allow_html=True)

# ── Tab 4: Correlation Matrix ─────────────────────────────────────────────────
with tab4:
    st.markdown("### Correlation Matrix — Numerical Features")

    df_corr = df.copy()
    df_corr["Churn_num"] = df_corr["Churn"].map({"No": 0, "Yes": 1})
    df_corr["gender_num"] = df_corr["gender"].map({"Female": 0, "Male": 1})

    num_features = ["SeniorCitizen", "gender_num", "tenure", "MonthlyCharges",
                    "TotalCharges", "Churn_num"]
    corr_matrix = df_corr[num_features].corr()

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 12},
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        showscale=True,
    ))
    fig_corr.update_layout(
        title=dict(text="Correlation Matrix", font=dict(size=16)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=500,
        width=700,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("#### Correlation with Churn")
    churn_corr = corr_matrix["Churn_num"].drop("Churn_num").sort_values(
        key=abs, ascending=False
    )
    for feat, val in churn_corr.items():
        color = "#ef4444" if val > 0 else "#22c55e"
    st.markdown(
            f"<span style='color: {color}; font-weight: 600;'>{feat}</span>: "f"<span style='color: #fafafa;'>{val:.3f}</span>",
            unsafe_allow_html=True,
        )

# ── Raw Data Preview ──────────────────────────────────────────────────────────
st.divider()
with st.expander("View Raw Dataset", expanded=False):
    st.dataframe(df, use_container_width=True, height=400)
    st.caption(f"Showing {len(df):,} rows × {df.shape[1]} columns")
