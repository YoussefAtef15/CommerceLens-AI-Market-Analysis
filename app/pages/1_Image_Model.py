"""
pages/1_Image_Model.py
-----------------------
Image-only meal risk prediction using the CNN encoder + classifier.
"""

import sys, os
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
from pathlib import Path
import glob
import random

from components.uploader import render_image_uploader, render_image_preview
from components.prediction_card import (
    render_prediction_card,
    render_section_header,
    render_info_box,
)
from components.charts import show_probability_bars, show_risk_gauge
from utils.inference import predict_from_image

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Image Model · DiaMeal AI", page_icon="🖼️", layout="wide")

CSS_PATH = Path(APP_DIR) / "styles" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{open(CSS_PATH, encoding='utf-8').read()}</style>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
render_section_header(
    "🖼️", "Image Risk Analyzer",
    "Upload a meal photo — our CNN analyzes visual features to classify diabetic risk."
)

st.markdown("""
<div class="glass-card animate-fadein" style="margin-bottom:1.5rem;">
    <p style="color:#6a8aaa; margin:0; font-size:0.9rem;">
        The <strong style="color:#00d4ff;">Image Encoder</strong> is a convolutional neural network 
        trained to extract 128-dimensional visual embeddings from meal photos.
        The <strong style="color:#00d4ff;">Classifier Head</strong> then maps these embeddings 
        to <span style="color:#00ff9d;">Safe</span> / <span style="color:#ff9a00;">Risky</span> / 
        <span style="color:#ff3a5c;">Dangerous</span> with calibrated probabilities.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown("#### 📤 Upload Meal Image")

    # Upload widget
    uploaded = render_image_uploader(key="img_model_upload")

    # --- Sample images from dataset ---
    ROOT = Path(APP_DIR).parent
    sample_dirs = [
        ROOT / "data" / "images" / "safe",
        ROOT / "data" / "images" / "risky",
        ROOT / "data" / "images" / "dangerous",
    ]
    sample_files = []
    for d in sample_dirs:
        if d.exists():
            files = list(d.glob("*.jpg")) + list(d.glob("*.png"))
            sample_files.extend(files[:5])

    if sample_files:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🎲 Or Try a Sample")
        if st.button("🔀 Load Random Sample", key="rand_sample_btn", use_container_width=True):
            st.session_state["sample_img"] = random.choice(sample_files)

    # Show preview (uploaded or sample)
    active_source = None
    if uploaded is not None:
        active_source = uploaded
        render_image_preview(uploaded, "Uploaded Meal")
    elif "sample_img" in st.session_state and st.session_state["sample_img"]:
        active_source = st.session_state["sample_img"]
        render_image_preview(active_source, f"Sample — {Path(active_source).parent.name.capitalize()}")

with right_col:
    st.markdown("#### 🧠 Prediction Results")

    if active_source is None:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">🖼️</div>
            <div style="color:#6a8aaa;">
                Upload a meal image on the left<br>to run AI inference.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("🔬 Running CNN inference…"):
            try:
                # Reset stream position for uploaded files
                if hasattr(active_source, "seek"):
                    active_source.seek(0)
                result = predict_from_image(active_source)

                # Reset again for rendering
                if hasattr(active_source, "seek"):
                    active_source.seek(0)

                label      = result["label"]
                confidence = result["confidence"]
                probs      = result["probs"]

                render_prediction_card(
                    label=label,
                    confidence=confidence,
                    probs=probs,
                    model_name="Image CNN",
                    show_advice=True,
                )
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()

        # Charts below result
        st.markdown("<br>", unsafe_allow_html=True)
        tab_bar, tab_gauge = st.tabs(["📊 Probability Bars", "🎯 Risk Gauge"])
        with tab_bar:
            show_probability_bars(probs, "Image Model Probabilities")
        with tab_gauge:
            show_risk_gauge(confidence, label)

# ── Model Info Expander ───────────────────────────────────────────────────────
with st.expander("🔧 Model Architecture Details", expanded=False):
    st.markdown("""
    | Component | Details |
    |---|---|
    | **Encoder Type** | Custom CNN (4 conv blocks + AdaptiveAvgPool) |
    | **Input Size**   | 224 × 224 × 3 (RGB, ImageNet-normalized) |
    | **Embedding Dim**| 128 |
    | **Classifier**   | 128 → 64 → 3 (Softmax) |
    | **Dropout**      | 0.3 |
    | **Training Loss**| CrossEntropyLoss with class weighting |
    | **Optimizer**    | Adam (lr=1e-4, weight_decay=1e-4) |
    """)

render_info_box(
    "This model uses <b>visual features only</b>. For the most accurate results, use the "
    "<b>Fusion Model</b> which combines image, nutrition, and clinical data.",
    kind="info",
)
