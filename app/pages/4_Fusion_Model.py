"""
pages/4_Fusion_Model.py
------------------------
Multimodal Fusion: image + nutrition + clinical → combined risk prediction
with model comparison visualizations.
"""

import sys, os
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
from pathlib import Path
import random

from components.uploader import render_image_uploader, render_image_preview
from components.prediction_card import (
    render_prediction_card,
    render_mini_card,
    render_section_header,
    render_info_box,
)
from components.charts import (
    show_probability_bars,
    show_model_radar,
    show_model_comparison,
    show_risk_gauge,
)
from utils.inference import predict_fusion

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fusion Model · DiaMeal AI", page_icon="⚡", layout="wide")

CSS_PATH = Path(APP_DIR) / "styles" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{open(CSS_PATH, encoding='utf-8').read()}</style>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
render_section_header(
    "⚡", "Multimodal Fusion Analyzer",
    "Combine image, nutrition, and clinical data for maximum prediction accuracy."
)

st.markdown("""
<div class="glass-card animate-fadein" style="margin-bottom:1.5rem;">
    <p style="color:#6a8aaa; margin:0; font-size:0.9rem;">
        The <strong style="color:#00d4ff;">Fusion Model</strong> combines three encoders —
        image (EfficientNet-B0 &rarr; 32-dim), nutrition (MLP &rarr; 16-dim), and clinical
        (MLP &rarr; 16-dim) — into a unified 64-dim representation for final risk classification.
        Individual model outputs are shown alongside for direct comparison.
    </p>
</div>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# INPUT TABS
# ═════════════════════════════════════════════════════════════════════════════
tab_img, tab_nut, tab_cli = st.tabs(["Image", "Nutrition", "Clinical"])

# ── Image Tab ─────────────────────────────────────────────────────────────────
with tab_img:
    st.markdown("**Upload Meal Image**")
    uploaded = render_image_uploader(key="fusion_img_upload")

    ROOT = Path(APP_DIR).parent
    sample_dirs = [
        ROOT / "data" / "images" / "safe",
        ROOT / "data" / "images" / "risky",
        ROOT / "data" / "images" / "dangerous",
    ]
    sample_files = []
    for d in sample_dirs:
        if d.exists():
            sample_files.extend(list(d.glob("*.jpg"))[:3])

    if sample_files and st.button("🔀 Use Random Sample Image", key="fus_rand_img"):
        st.session_state["fus_sample_img"] = random.choice(sample_files)

    active_img = None
    if uploaded:
        active_img = uploaded
        render_image_preview(uploaded, "Fusion — Meal Image")
    elif "fus_sample_img" in st.session_state:
        active_img = st.session_state["fus_sample_img"]
        render_image_preview(active_img, f"Sample — {Path(active_img).parent.name.capitalize()}")

    if active_img:
        st.session_state["fus_img"] = active_img

# ── Nutrition Tab ─────────────────────────────────────────────────────────────
with tab_nut:
    st.markdown("**Enter Nutritional Values**")
    n_col1, n_col2 = st.columns(2)
    with n_col1:
        f_calories = st.number_input("🔥 Calories", min_value=0.0, max_value=5000.0, value=350.0, step=10.0, key="fus_cal")
        f_fat      = st.number_input("🧈 Fat (g)",  min_value=0.0, max_value=300.0,  value=15.0,  step=1.0,  key="fus_fat")
        f_sugar    = st.number_input("🍬 Sugar (g)",min_value=0.0, max_value=300.0,  value=5.0,   step=1.0,  key="fus_sugar")
        f_sodium   = st.number_input("🧂 Sodium (mg)", min_value=0.0, max_value=20000.0, value=400.0, step=10.0, key="fus_sodium")
    with n_col2:
        f_carbs    = st.number_input("🍞 Carbs (g)",   min_value=0.0, max_value=500.0,  value=30.0,  step=1.0,  key="fus_carbs")
        f_protein  = st.number_input("🥩 Protein (g)", min_value=0.0, max_value=300.0,  value=20.0,  step=1.0,  key="fus_prot")
        f_fiber    = st.number_input("🌾 Fiber (g)",   min_value=0.0, max_value=100.0,  value=3.0,   step=0.5,  key="fus_fiber")

# ── Clinical Tab ──────────────────────────────────────────────────────────────
with tab_cli:
    st.markdown("**Enter Patient Health Data**")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        c_age     = st.number_input("Age",        min_value=1,   max_value=120,  value=45,    step=1,   key="fus_age")
        c_hba1c   = st.number_input("HbA1c (%)",  min_value=3.0, max_value=20.0, value=6.0,   step=0.1, key="fus_hba1c")
        c_hypert  = int(st.checkbox("Hypertension", key="fus_hypert"))
    with p_col2:
        c_bmi     = st.number_input("BMI",         min_value=10.0, max_value=60.0, value=25.0, step=0.1, key="fus_bmi")
        c_glucose = st.number_input("Blood Glucose (mg/dL)", min_value=50.0, max_value=500.0, value=110.0, step=1.0, key="fus_glucose")
        c_heart   = int(st.checkbox("Heart Disease", key="fus_heart"))
        c_gender  = st.selectbox("Gender", ["Male","Female","Unknown"], key="fus_gender")
    c_smoking = st.selectbox("Smoking History", ["never","former","current","unknown"], key="fus_smoke")

# ═════════════════════════════════════════════════════════════════════════════
# RUN BUTTON
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)

active_img_src = st.session_state.get("fus_img", None)

img_ready = active_img_src is not None
if not img_ready:
    st.warning("⚠️ Please upload or select a meal image in the **Image** tab before running fusion inference.")

run_fusion = st.button(
    "⚡ Run Multimodal Fusion Analysis",
    key="fus_run_btn",
    type="primary",
    use_container_width=True,
    disabled=not img_ready,
)

# ═════════════════════════════════════════════════════════════════════════════
# INFERENCE & RESULTS
# ═════════════════════════════════════════════════════════════════════════════
if run_fusion and img_ready:
    with st.spinner("Running full multimodal fusion pipeline…"):
        try:
            if hasattr(active_img_src, "seek"):
                active_img_src.seek(0)

            all_results = predict_fusion(
                image_source=active_img_src,
                calories=f_calories, carbs=f_carbs, fat=f_fat, protein=f_protein,
                sugar=f_sugar, fiber=f_fiber, sodium=f_sodium,
                age=c_age, bmi=c_bmi, hbA1c_level=c_hba1c, blood_glucose=c_glucose,
                hypertension=c_hypert, heart_disease=c_heart,
                gender=c_gender, smoking_history=c_smoking,
            )
            st.session_state["fus_results"] = all_results
        except FileNotFoundError as e:
            st.error(f"**Model file not found:** `{e}`  \nMake sure all `.pth` files exist under `models/`.")
            st.stop()
        except RuntimeError as e:
            st.error(f"**PyTorch runtime error:** {e}  \nThis usually indicates a shape mismatch. Check your inputs.")
            st.stop()
        except Exception as e:
            import traceback
            st.error(f"**Fusion inference failed:** {e}")
            with st.expander("Show technical details"):
                st.code(traceback.format_exc(), language="python")
            st.stop()

if "fus_results" in st.session_state:
    all_results = st.session_state["fus_results"]
    fusion_res  = all_results["fusion"]

    st.markdown("---")
    st.markdown("## Fusion Model — Final Verdict")

    # Main fusion prediction card
    render_prediction_card(
        label=fusion_res["label"],
        confidence=fusion_res["confidence"],
        probs=fusion_res["probs"],
        model_name="Multimodal Fusion",
        show_advice=True,
    )

    st.markdown("---")
    st.markdown("### 📊 Individual Model Comparison")

    # Mini cards row
    mini_cols = st.columns(3)
    for col, (key, name) in zip(mini_cols, [("image","Image"), ("nutrition","Nutrition"), ("clinical","Clinical")]):
        if key in all_results:
            r = all_results[key]
            col.markdown(render_mini_card(r["label"], r["confidence"], name), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Comparison Charts
    chart_tab1, chart_tab2, chart_tab3, chart_tab4 = st.tabs([
        "Fusion Probs", "Radar Chart", "Side-by-Side", "Gauge"
    ])
    with chart_tab1:
        show_probability_bars(fusion_res["probs"], "Fusion Model Probabilities")
    with chart_tab2:
        show_model_radar(all_results)
    with chart_tab3:
        show_model_comparison(all_results)
    with chart_tab4:
        show_risk_gauge(fusion_res["confidence"], fusion_res["label"])

    # Detailed comparison table
    with st.expander("📋 Detailed Probability Table", expanded=False):
        import pandas as pd
        rows = []
        for model_key, label in [("image","Image CNN"), ("nutrition","Nutrition MLP"), ("clinical","Clinical MLP"), ("fusion","Fusion")]:
            if model_key in all_results:
                r = all_results[model_key]
                rows.append({
                    "Model":     label,
                    "Prediction":r["label"].upper(),
                    "Confidence":f"{r['confidence']*100:.1f}%",
                    "P(Safe)":   f"{r['probs'].get('safe',0)*100:.1f}%",
                    "P(Risky)":  f"{r['probs'].get('risky',0)*100:.1f}%",
                    "P(Dangerous)": f"{r['probs'].get('dangerous',0)*100:.1f}%",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

render_info_box(
    "The Fusion Model achieved the highest performance across all evaluation metrics, "
    "outperforming individual unimodal models by leveraging complementary information "
    "from all three data modalities simultaneously.",
    kind="success",
)
