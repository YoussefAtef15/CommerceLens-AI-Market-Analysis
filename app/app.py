"""
app.py — DiaMeal AI · Landing / Home Page
==========================================
Streamlit multi-page app entry point.
Run with:  streamlit run app/app.py
"""

import sys
import os

# Add the app directory to sys.path so pages can import components/utils
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DiaMeal AI · Diabetic Meal Risk Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject Global CSS ─────────────────────────────────────────────────────────
CSS_PATH = Path(__file__).parent / "styles" / "style.css"
if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:1rem 0 1.5rem;">
        <div style="
            font-family:'Orbitron',sans-serif;
            font-size:1.4rem;
            font-weight:900;
            background: linear-gradient(135deg,#00d4ff,#1a6dff);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
            background-clip:text;
            filter: drop-shadow(0 0 12px rgba(0,212,255,0.5));
        ">⚕️ DiaMeal AI</div>
        <div style="color:#6a8aaa; font-size:0.75rem; margin-top:0.25rem; letter-spacing:0.1em;">
            DIABETIC MEAL RISK ANALYZER
        </div>
    </div>
    <hr style="border-color:rgba(0,212,255,0.15); margin:0 0 1rem;">
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="color:#6a8aaa; font-size:0.78rem; padding:0 0.25rem;">
        <b style="color:#00d4ff;">AI Models</b><br>
        <ul style="margin:0.5rem 0; padding-left:1.2rem; line-height:2;">
            <li>Image CNN</li>
            <li>Nutrition MLP</li>
            <li>Clinical MLP</li>
            <li>Multimodal Fusion</li>
        </ul>
    </div>
    <hr style="border-color:rgba(0,212,255,0.1);">
    <div style="color:#6a8aaa; font-size:0.78rem; padding:0 0.25rem;">
        <b style="color:#00d4ff;">Risk Classes</b><br>
        <ul style="margin:0.5rem 0; padding-left:1.2rem; line-height:2;">
            <li><span style="color:#00ff9d;">●</span> Safe</li>
            <li><span style="color:#ff9a00;">●</span> Risky</li>
            <li><span style="color:#ff3a5c;">●</span> Dangerous</li>
        </ul>
    </div>
    <hr style="border-color:rgba(0,212,255,0.1);">
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background:rgba(0,212,255,0.05);
        border:1px solid rgba(0,212,255,0.15);
        border-radius:12px;
        padding:0.85rem;
        font-size:0.75rem;
        color:#6a8aaa;
        text-align:center;
        margin-top:1rem;
    ">
        <span style="color:#00d4ff; font-weight:600;">Neural Networks &amp; Deep Learning</span><br>
        <span style="opacity:0.7;">HNU &nbsp;·&nbsp; 2026</span>
    </div>
    """, unsafe_allow_html=True)

# ── Hero Section ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-section animate-fadeup">
    <div class="hero-badge">AI-Powered Healthcare Platform</div>
    <h1 class="neon-title">DiaMeal AI</h1>
    <p style="
        font-family:'Orbitron',sans-serif;
        font-size:1rem;
        color:rgba(0,212,255,0.7);
        letter-spacing:0.15em;
        margin:-0.5rem 0 1rem;
    ">DIABETIC MEAL RISK ANALYZER</p>
    <p class="hero-subtitle">
        A multimodal deep learning system that analyzes meal images, nutritional macros,
        and patient clinical data to classify dietary risk for diabetic patients.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Animated Divider ──────────────────────────────────────────────────────────
st.markdown("""
<div style="
    height:2px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
    margin: 1.5rem 0;
    border-radius:2px;
    animation: glowPulse 3s ease-in-out infinite;
"></div>
""", unsafe_allow_html=True)

# ── Stats Row ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
stats = [
    ("14K+", "Meal Samples"),
    ("4", "AI Models"),
    ("3", "Risk Classes"),
    ("92.3%", "Fusion Accuracy"),
    ("13", "Clinical Features"),
]
for col, (val, label) in zip([c1, c2, c3, c4, c5], stats):
    col.markdown(f"""
    <div class="metric-card animate-fadeup">
        <div class="metric-value">{val}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Feature Grid ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="feature-grid animate-fadein">
    <div class="feature-item delay-1">
        <div class="feature-icon">&#9635;</div>
        <div class="feature-name">Image Analysis</div>
        <div class="feature-desc">CNN-based visual recognition from meal photos</div>
    </div>
    <div class="feature-item delay-2">
        <div class="feature-icon">&#8853;</div>
        <div class="feature-name">Nutrition Model</div>
        <div class="feature-desc">MLP on calories, carbs, fat, protein &amp; more</div>
    </div>
    <div class="feature-item delay-3">
        <div class="feature-icon">&#8853;</div>
        <div class="feature-name">Clinical Model</div>
        <div class="feature-desc">Patient profile: age, BMI, glucose, HbA1c</div>
    </div>
    <div class="feature-item delay-4">
        <div class="feature-icon">&#9670;</div>
        <div class="feature-name">Fusion Model</div>
        <div class="feature-desc">Combines all three modalities for maximum accuracy</div>
    </div>
    <div class="feature-item delay-5">
        <div class="feature-icon">&#9636;</div>
        <div class="feature-name">Analytics Dashboard</div>
        <div class="feature-desc">Confusion matrices, metrics &amp; dataset insights</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── How It Works ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="glass-card animate-fadein">
    <h2 style="margin-top:0;">How DiaMeal AI Works</h2>
    <div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1.5rem; margin-top:1rem;">
        <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#00d4ff; margin-bottom:0.5rem; font-family:'Orbitron',sans-serif;">01</div>
            <div style="font-weight:700; color:#e8f4ff;">Input Data</div>
            <div style="font-size:0.85rem; color:#6a8aaa; margin-top:0.35rem;">Upload a meal photo or enter nutritional &amp; clinical values</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#00d4ff; margin-bottom:0.5rem; font-family:'Orbitron',sans-serif;">02</div>
            <div style="font-weight:700; color:#e8f4ff;">AI Encoding</div>
            <div style="font-size:0.85rem; color:#6a8aaa; margin-top:0.35rem;">Each encoder extracts a 128-dim embedding from the input modality</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#00d4ff; margin-bottom:0.5rem; font-family:'Orbitron',sans-serif;">03</div>
            <div style="font-weight:700; color:#e8f4ff;">Fusion</div>
            <div style="font-size:0.85rem; color:#6a8aaa; margin-top:0.35rem;">Embeddings are concatenated and fed into the fusion classifier</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800; color:#00d4ff; margin-bottom:0.5rem; font-family:'Orbitron',sans-serif;">04</div>
            <div style="font-weight:700; color:#e8f4ff;">Risk Score</div>
            <div style="font-size:0.85rem; color:#6a8aaa; margin-top:0.35rem;">Final output: Safe · Risky · Dangerous with confidence scores</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Navigation Cards ──────────────────────────────────────────────────────────
st.markdown("### Quick Navigation")

nav_col1, nav_col2 = st.columns(2)
with nav_col1:
    st.markdown("""
    <div class="glass-card animate-fadeup delay-1" style="margin-bottom:1rem;">
        <h3 style="color:#00d4ff; margin-top:0;">Image Model</h3>
        <p style="color:#6a8aaa; font-size:0.88rem;">Upload a meal photo and get instant AI-powered risk assessment using our CNN encoder.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card animate-fadeup delay-3">
        <h3 style="color:#00d4ff; margin-top:0;">Clinical Model</h3>
        <p style="color:#6a8aaa; font-size:0.88rem;">Enter patient health data (age, BMI, glucose, HbA1c) for personalized risk scoring.</p>
    </div>
    """, unsafe_allow_html=True)

with nav_col2:
    st.markdown("""
    <div class="glass-card animate-fadeup delay-2" style="margin-bottom:1rem;">
        <h3 style="color:#00d4ff; margin-top:0;">Nutrition Model</h3>
        <p style="color:#6a8aaa; font-size:0.88rem;">Input macro-nutrients (calories, carbs, fat, protein) for nutritional risk analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card animate-fadeup delay-4">
        <h3 style="color:#00d4ff; margin-top:0;">Fusion Model</h3>
        <p style="color:#6a8aaa; font-size:0.88rem;">Combine all three modalities for our most accurate multimodal prediction with model comparison.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="
    text-align:center;
    padding:2rem 1rem;
    border-top:1px solid rgba(0,212,255,0.1);
    margin-top:2rem;
    color:#6a8aaa;
    font-size:0.82rem;
">
    <span style="color:#00d4ff; font-family:'Orbitron',sans-serif; font-size:0.9rem;">DiaMeal AI</span>
    &nbsp;·&nbsp; Neural Networks & Deep Learning · 2026 &nbsp;·&nbsp;
    Built with <span style="color:#ff3a5c;">❤️</span> and PyTorch
</div>
""", unsafe_allow_html=True)
