"""Multi-Stage Customer Intelligence System
=============================================
Main Streamlit application entry point.

Run: streamlit run streamlit_app/app.py
"""
import streamlit as st
import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Intelligence System",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com/",
        "Report a Bug": "https://github.com/",
        "About": "Multi-Stage Customer Intelligence System — Built with Streamlit, Scikit-learn & AWS",
    },
)

# ── Load Custom CSS ───────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style="text-align: center; padding: 1rem 0;">
        <h1 style="font-size: 1.5rem; margin: 0;"></h1>
        <h3 style="margin: 0.25rem 0; font-size: 1rem; color: #fafafa;">Customer Intelligence</h3>
        <p style="color: #71717a; font-size: 0.75rem; margin: 0;">Multi-Stage ML System</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""<div style="padding: 0.75rem; background: rgba(59, 130, 246, 0.08);
                border-radius: 12px; border: 1px solid rgba(59, 130, 246, 0.2);">
        <p style="color: #a1a1aa; font-size: 0.8rem; margin: 0;">
            <strong style="color: #3b82f6;">Tech Stack</strong><br>
            Python · Scikit-learn · XGBoost<br>
            Streamlit · FastAPI · AWS
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""<div style="padding: 0.75rem; background: rgba(34, 197, 94, 0.08);
                border-radius: 12px; border: 1px solid rgba(34, 197, 94, 0.2);">
        <p style="color: #a1a1aa; font-size: 0.8rem; margin: 0;">
            <strong style="color: #22c55e;">Dataset</strong><br>
            IBM Telco Customer Churn<br>
            7,043 customers · 21 features
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Navigation info
    st.markdown("""<div style="color: #71717a; font-size: 0.75rem; padding: 0 0.5rem;">
        <p> Use the sidebar pages to navigate:</p>
        <p> Dashboard ·  Predict<br>
         Batch Upload ·  Analytics<br>
         Segmentation ·  Recommendations</p>
    </div>
    """, unsafe_allow_html=True)


# ── Main Page — Landing / Overview ────────────────────────────────────────────
st.markdown("""<div class="animate-fade-in">
    <h1 style="font-size: 2.5rem; text-align: center; margin-bottom: 0.25rem;">
         Multi-Stage Customer Intelligence System
    </h1>
    <p style="text-align: center; color: #a1a1aa; font-size: 1.1rem; margin-bottom: 2rem;">
        End-to-end ML pipeline for churn prediction, risk scoring, customer segmentation & retention recommendations
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Feature Showcase ──────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""<div class="kpi-card animate-fade-in">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Churn Prediction</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            Predict customer churn with probability scores using
            ensemble ML models (XGBoost, Random Forest, Gradient Boosting)
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""<div class="kpi-card animate-fade-in"style="animation-delay: 0.1s;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Risk Scoring</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            Automatic risk tier assignment (High / Medium / Low)
            based on churn probability thresholds
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""<div class="kpi-card animate-fade-in"style="animation-delay: 0.2s;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Segmentation</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            K-Means customer segmentation into Loyal, At-Risk,
            Inactive & Premium segments
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""<div class="kpi-card animate-fade-in"style="animation-delay: 0.3s;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Recommendations</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            Personalised retention strategies generated
            by a rule-based recommendation engine
        </p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""<div class="kpi-card animate-fade-in"style="animation-delay: 0.4s;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Analytics Dashboard</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            Interactive visualizations with model performance
            metrics, ROC curves & feature importance
        </p>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""<div class="kpi-card animate-fade-in"style="animation-delay: 0.5s;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;"></div>
        <h3 style="margin: 0; font-size: 1.1rem;">Cloud Deployed</h3>
        <p style="color: #a1a1aa; font-size: 0.85rem; margin-top: 0.5rem;">
            AWS EC2 + S3 deployment with FastAPI REST API
            for real-time predictions at scale
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Architecture Overview ────────────────────────────────────────────────────
st.markdown("##  System Architecture")

st.markdown("""```
┌─────────────────────────────────────────────────────────────────────┐
│                    MULTI-STAGE CUSTOMER INTELLIGENCE                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐    │
│  │ Raw Data │──│ Preprocess│──│ Feature  │──│ Model Train  │    │
│  │ (CSV)    │   │ & Clean  │   │ Engineer │   │ (5 Models)   │    │
│  └──────────┘   └──────────┘   └──────────┘   └──────┬───────┘    │
│                                                       │             │
│  ┌──────────────────────────────────────────────────┐ │             │
│  │              Intelligence Layer                   │┘             │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │              │
│  │  │   Risk   │  │ Customer │  │  Retention    │  │              │
│  │  │ Scoring  │  │ Segments │  │ Recommender   │  │              │
│  │  └──────────┘  └──────────┘  └───────────────┘  │              │
│  └──────────────────────────────────────────────────┘              │
│                         │                                           │
│     ┌──────────────────┼────────────────────┐                      │
│     ▼                  ▼                    ▼                       │
│  ┌──────────┐   ┌──────────┐        ┌──────────┐                  │
│  │ Streamlit│   │ FastAPI  │        │  AWS S3  │                  │
│  │Dashboard │   │  REST    │        │ Storage  │                  │
│  └──────────┘   └──────────┘        └──────────┘                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```
""")

# ── Quick Start ───────────────────────────────────────────────────────────────
st.markdown("##  Quick Start")

st.markdown("""<div style="background: rgba(26, 29, 41, 0.85); border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px; padding: 1.5rem; margin: 1rem 0;">
    <p style="color: #a1a1aa; margin-bottom: 0.75rem;">
        <strong style="color: #3b82f6;">Step 1:</strong> Navigate to the
        <strong style="color: #fafafa;"> Dashboard</strong> page for data exploration & EDA
    </p>
    <p style="color: #a1a1aa; margin-bottom: 0.75rem;">
        <strong style="color: #8b5cf6;">Step 2:</strong> Use the
        <strong style="color: #fafafa;"> Predict</strong> page for manual single-customer predictions
    </p>
    <p style="color: #a1a1aa; margin-bottom: 0.75rem;">
        <strong style="color: #22c55e;">Step 3:</strong> Upload a CSV on the
        <strong style="color: #fafafa;"> Batch Upload</strong> page for bulk predictions
    </p>
    <p style="color: #a1a1aa; margin-bottom: 0;">
        <strong style="color: #f59e0b;">Step 4:</strong> Explore model performance on
        <strong style="color: #fafafa;"> Analytics</strong> and retention strategies on
        <strong style="color: #fafafa;"> Recommendations</strong>
    </p>
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""<div style="text-align: center; color: #71717a; font-size: 0.8rem; padding: 1rem 0;
            border-top: 1px solid rgba(255, 255, 255, 0.08);">
    <p>Multi-Stage Customer Intelligence System v1.0.0</p>
    <p>Built by Ninad Joshi & Rajvi Thacker · Internship Project · 2025</p>
    <p>Python · Scikit-learn · XGBoost · Streamlit · FastAPI · AWS</p>
</div>
""", unsafe_allow_html=True)
