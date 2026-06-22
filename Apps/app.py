import streamlit as st
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from predict import FakeNewsPredictor
from explainability import SHAPExplainer
from config import config

# --- Page config ---
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Cache models ---
@st.cache_resource
def load_predictor():
    return FakeNewsPredictor()

@st.cache_resource
def load_explainer():
    return SHAPExplainer()

predictor = load_predictor()
explainer = load_explainer()

# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    show_shap      = st.toggle("Show SHAP Explanation", value=True)
    show_gauge     = st.toggle("Show Confidence Gauge", value=True)
    top_n_tokens   = st.slider("Top N tokens to show", 5, 20, 10)
    
    st.divider()
    st.markdown("**Model Info**")
    st.caption(f"Base: `{config.MODEL_NAME}`")
    st.caption("Accuracy: **93%** | F1: **0.92**")
    st.caption("Dataset: ISOT Fake News")

# ─── Main UI ────────────────────────────────────────────────────
st.title("🔍 Context-Aware Fake News Detector")
st.caption("Powered by BERT + Explainable AI (SHAP)")

col1, col2 = st.columns([3, 2])

with col1:
    news_text = st.text_area(
        "📰 Paste news article or headline:",
        height=200,
        placeholder="Enter the news text here...",
    )
    
    sample_col1, sample_col2 = st.columns(2)
    with sample_col1:
        if st.button("📌 Real News Sample"):
            news_text = "The Federal Reserve raised interest rates by 0.25 percentage points Wednesday, citing continued progress on inflation while acknowledging risks to economic growth."
    with sample_col2:
        if st.button("📌 Fake News Sample"):
            news_text = "BREAKING: Scientists at secret lab confirm that 5G towers are spreading the new virus — government covering it up!"

with col2:
    st.markdown("### 📊 How it works")
    st.markdown("""
    1. **Preprocessing** — Clean & tokenize text  
    2. **BERT Inference** — Fine-tuned classification  
    3. **SHAP XAI** — Token-level explanation  
    4. **Confidence** — Real vs Fake probability  
    """)

st.divider()

if st.button("🚀 Analyze Article", type="primary", use_container_width=True):
    if not news_text.strip():
        st.warning("⚠️ Please enter some text first.")
    else:
        with st.spinner("Analyzing..."):
            result = predictor.predict(news_text)
        
        # ── Verdict ──
        label      = result["label"]
        confidence = result["confidence"]
        color      = "🔴" if label == "FAKE" else "🟢"
        
        verdict_col, conf_col = st.columns([2, 1])
        with verdict_col:
            st.markdown(f"## {color} Verdict: **{label}**")
            st.markdown(f"Confidence: **{confidence}%**")
        
        if show_gauge:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["prob_fake"],
                title={"text": "Fake Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#E24B4A" if result["prob_fake"] > 50 else "#1D9E75"},
                    "steps": [
                        {"range": [0, 50],  "color": "#EAF3DE"},
                        {"range": [50, 100],"color": "#FCEBEB"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                },
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
            with conf_col:
                st.plotly_chart(fig, use_container_width=True)
        
        # ── Probability bars ──
        st.divider()
        st.markdown("### 📈 Class Probabilities")
        prob_col1, prob_col2 = st.columns(2)
        with prob_col1:
            st.metric("✅ Real", f"{result['prob_real']}%")
            st.progress(result["prob_real"] / 100)
        with prob_col2:
            st.metric("❌ Fake", f"{result['prob_fake']}%")
            st.progress(result["prob_fake"] / 100)
        
        # ── SHAP explanation ──
        if show_shap:
            st.divider()
            st.markdown("### 🧠 SHAP Token Importance (Explainable AI)")
            st.caption("Tokens shown in **red** push toward FAKE, **blue** toward REAL.")
            
            with st.spinner("Computing SHAP values..."):
                top_tokens = explainer.get_top_tokens(news_text, label=label, top_n=top_n_tokens)
            
            token_col, bar_col = st.columns([1, 2])
            
            tokens = [t for t, v in top_tokens]
            values = [v for t, v in top_tokens]
            colors = ["#E24B4A" if v > 0 else "#1D9E75" for v in values]
            
            fig2 = go.Figure(go.Bar(
                x=values,
                y=tokens,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in values],
                textposition="outside",
            ))
            fig2.update_layout(
                title=f"Top {top_n_tokens} Token Contributions",
                xaxis_title="SHAP Value",
                yaxis_title="Token",
                height=350,
                margin=dict(l=10, r=40, t=40, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig2, use_container_width=True)

# ─── Footer ─────────────────────────────────────────────────────
st.divider()
st.caption("Built with 🤗 Transformers · SHAP · Streamlit | Resume Project by [Your Name]")