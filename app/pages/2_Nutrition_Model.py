"""
pages/2_Nutrition_Model.py
---------------------------
Nutritional feature-based meal risk prediction.
"""

import sys, os
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
import pandas as pd
import random
from pathlib import Path

from components.prediction_card import (
    render_prediction_card,
    render_section_header,
    render_info_box,
)
from components.charts import show_probability_bars, show_risk_gauge, show_feature_bar
from utils.inference import predict_from_nutrition

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Nutrition Model · DiaMeal AI", page_icon="🥗", layout="wide")

CSS_PATH = Path(APP_DIR) / "styles" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{open(CSS_PATH, encoding='utf-8').read()}</style>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
render_section_header(
    "🥗", "Nutrition Risk Analyzer",
    "Enter macro and micro-nutrient values to predict diabetic meal risk."
)

st.markdown("""
<div class="glass-card animate-fadein" style="margin-bottom:1.5rem;">
    <p style="color:#6a8aaa; margin:0; font-size:0.9rem;">
        The <strong style="color:#00d4ff;">Nutrition MLP Encoder</strong> maps 7 nutritional features
        to a 128-dimensional embedding, then the classifier head predicts the risk class.
        Features are automatically scaled using the training distribution.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sample presets ────────────────────────────────────────────────────────────
PRESETS = {
    "🥗 Green Salad (Safe)":         dict(calories=126, carbs=10, fat=10, protein=2,  sugar=3,  fiber=6, sodium=9),
    "🍕 Pepperoni Pizza (Risky)":    dict(calories=400, carbs=39, fat=25, protein=8,  sugar=8,  fiber=4, sodium=1904),
    "🍰 Chocolate Cake (Dangerous)": dict(calories=735, carbs=88, fat=41, protein=9,  sugar=63, fiber=3, sodium=458),
    "🐟 Grilled Salmon (Safe)":      dict(calories=329, carbs=2,  fat=22, protein=30, sugar=1,  fiber=1, sodium=327),
    "🌮 Shrimp Tacos (Dangerous)":   dict(calories=567, carbs=60, fat=23, protein=31, sugar=15, fiber=8, sodium=951),
}

# ── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown("#### 🎛️ Nutritional Inputs")

    # Preset selector
    preset_choice = st.selectbox(
        "💡 Quick Preset",
        ["— Select a preset —"] + list(PRESETS.keys()),
        key="nut_preset",
    )

    defaults = {}
    if preset_choice != "— Select a preset —":
        defaults = PRESETS[preset_choice]

    # Input sliders / number inputs
    calories = st.number_input("🔥 Calories (kcal)",    min_value=0.0, max_value=5000.0, value=float(defaults.get("calories", 350)), step=10.0)
    carbs    = st.number_input("🍞 Carbohydrates (g)",  min_value=0.0, max_value=500.0,  value=float(defaults.get("carbs",    30)),  step=1.0)
    fat      = st.number_input("🧈 Total Fat (g)",      min_value=0.0, max_value=300.0,  value=float(defaults.get("fat",      15)),  step=1.0)
    protein  = st.number_input("🥩 Protein (g)",        min_value=0.0, max_value=300.0,  value=float(defaults.get("protein",  20)),  step=1.0)

    with st.expander("📊 Advanced Nutritional Data (optional)", expanded=False):
        sugar  = st.number_input("🍬 Sugar (g)",  min_value=0.0, max_value=300.0, value=float(defaults.get("sugar",  0)),  step=1.0)
        fiber  = st.number_input("🌾 Fiber (g)",  min_value=0.0, max_value=100.0, value=float(defaults.get("fiber",  0)),  step=0.5)
        sodium = st.number_input("🧂 Sodium (mg)",min_value=0.0, max_value=20000.0,value=float(defaults.get("sodium", 0)), step=10.0)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🔬 Analyze Nutritional Risk", key="nut_run_btn", type="primary", use_container_width=True)

with right_col:
    st.markdown("#### 🧠 Prediction Results")

    if not run_btn:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">🥗</div>
            <div style="color:#6a8aaa;">
                Fill in the nutritional values on the left<br>
                and click <b style="color:#00d4ff;">Analyze</b> to get your risk score.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("🔬 Running Nutrition MLP inference…"):
            try:
                result = predict_from_nutrition(
                    calories=calories, carbs=carbs, fat=fat, protein=protein,
                    sugar=sugar, fiber=fiber, sodium=sodium,
                )
                label      = result["label"]
                confidence = result["confidence"]
                probs      = result["probs"]

                render_prediction_card(
                    label=label,
                    confidence=confidence,
                    probs=probs,
                    model_name="Nutrition MLP",
                    show_advice=True,
                )
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()

        # Store in session for chart display
        st.session_state["nut_result"] = result
        st.session_state["nut_features"] = {
            "Calories": calories, "Carbs": carbs, "Fat": fat,
            "Protein": protein, "Sugar": sugar, "Fiber": fiber, "Sodium": sodium / 100,
        }

# ── Charts (always show after inference) ─────────────────────────────────────
if "nut_result" in st.session_state:
    st.markdown("---")
    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        show_probability_bars(
            st.session_state["nut_result"]["probs"],
            "Nutrition Model Probabilities"
        )
    with chart_c2:
        show_feature_bar(
            st.session_state["nut_features"],
            "Input Nutritional Values"
        )

# ── Dataset Sample Explorer ────────────────────────────────────────────────────
with st.expander("🔍 Dataset Explorer — Random Meal Samples", expanded=False):
    DATA_PATH = Path(APP_DIR).parent / "data" / "Diabetic Meal Nutrition Dataset.csv"
    if DATA_PATH.exists():
        import pandas as pd
        df = pd.read_csv(DATA_PATH)
        df_show = df[["meal_name","calories","carbs","fat","protein","label"]].dropna(subset=["calories"])
        # Color map
        def color_label(val):
            colors = {"safe": "color:#00ff9d", "risky": "color:#ff9a00", "dangerous": "color:#ff3a5c"}
            return colors.get(str(val).lower(), "")
        sample = df_show.sample(min(10, len(df_show)))
        st.dataframe(sample.reset_index(drop=True), use_container_width=True)
    else:
        st.info("Dataset CSV not found at expected path.")

# ── Info ──────────────────────────────────────────────────────────────────────
render_info_box(
    "Nutritional data for the model was sourced from a web-scraped dataset of 526 labeled meals. "
    "Features are standardized using the training-set scaler before inference.",
    kind="info",
)
