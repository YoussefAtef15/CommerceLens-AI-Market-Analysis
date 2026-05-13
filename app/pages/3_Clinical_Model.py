"""
pages/3_Clinical_Model.py
--------------------------
Clinical patient data-based diabetic meal risk prediction.
"""

import sys, os
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
from pathlib import Path

from components.prediction_card import (
    render_prediction_card,
    render_section_header,
    render_info_box,
    render_metric_row,
)
from components.charts import show_probability_bars, show_risk_gauge, show_feature_bar
from utils.inference import predict_from_clinical

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Clinical Model · DiaMeal AI", page_icon="🩺", layout="wide")

CSS_PATH = Path(APP_DIR) / "styles" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{open(CSS_PATH, encoding='utf-8').read()}</style>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
render_section_header(
    "🩺", "Clinical Risk Analyzer",
    "Enter patient health metrics for a personalized diabetic meal risk assessment."
)

st.markdown("""
<div class="glass-card animate-fadein" style="margin-bottom:1.5rem;">
    <p style="color:#6a8aaa; margin:0; font-size:0.9rem;">
        The <strong style="color:#00d4ff;">Clinical MLP Encoder</strong> processes 13 health features
        (age, BMI, HbA1c, blood glucose, hypertension, heart disease, gender, smoking history)
        through a 4-layer deep MLP, producing a 16-dim patient embedding for 3-class risk classification.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Clinical Presets ──────────────────────────────────────────────────────────
CLINICAL_PRESETS = {
    "👴 Elderly Diabetic (High Risk)":  dict(age=72, bmi=31.5, hba1c=8.5, glucose=220, hypertension=1, heart_disease=1, diabetes=1, gender="Male",   smoking="former"),
    "🧑 Young Healthy Adult (Safe)":    dict(age=28, bmi=22.0, hba1c=5.2, glucose=95,  hypertension=0, heart_disease=0, diabetes=0, gender="Female", smoking="never"),
    "👩 Middle-aged Prediabetic":       dict(age=47, bmi=27.8, hba1c=6.1, glucose=130, hypertension=0, heart_disease=0, diabetes=0, gender="Female", smoking="never"),
    "👨 Hypertensive Male (Risky)":     dict(age=58, bmi=29.0, hba1c=7.0, glucose=165, hypertension=1, heart_disease=0, diabetes=0, gender="Male",   smoking="current"),
}

# ── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown("#### 🏥 Patient Profile")

    preset_choice = st.selectbox(
        "💡 Quick Preset",
        ["— Select a preset —"] + list(CLINICAL_PRESETS.keys()),
        key="cli_preset",
    )
    defaults = {}
    if preset_choice != "— Select a preset —":
        defaults = CLINICAL_PRESETS[preset_choice]

    # ── Demographics ──────────────────────────────────────────────────────────
    st.markdown("**👤 Demographics**")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120,
                              value=int(defaults.get("age", 45)), step=1)
    with d_col2:
        gender = st.selectbox("Gender", ["Male", "Female", "Unknown"],
                              index=["Male","Female","Unknown"].index(defaults.get("gender","Male")))

    # ── Body Metrics ──────────────────────────────────────────────────────────
    st.markdown("**⚖️ Body Metrics**")
    bmi = st.slider("BMI (kg/m²)", min_value=10.0, max_value=60.0,
                    value=float(defaults.get("bmi", 25.0)), step=0.1,
                    help="Body Mass Index. Normal: 18.5–24.9")

    bmi_category = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
    bmi_color    = "#00ff9d" if bmi < 25 else "#ff9a00" if bmi < 30 else "#ff3a5c"
    st.markdown(f'<span style="color:{bmi_color}; font-size:0.85rem; font-weight:600;">BMI Category: {bmi_category}</span>', unsafe_allow_html=True)

    # ── Metabolic Markers ─────────────────────────────────────────────────────
    st.markdown("**🩸 Metabolic Markers**")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        hba1c = st.number_input("HbA1c Level (%)", min_value=3.0, max_value=20.0,
                                value=float(defaults.get("hba1c", 5.8)), step=0.1,
                                help="Glycated haemoglobin — indicator of average blood glucose.")
    with m_col2:
        glucose = st.number_input("Blood Glucose (mg/dL)", min_value=50.0, max_value=500.0,
                                  value=float(defaults.get("glucose", 110)), step=1.0)

    # ── Comorbidities ─────────────────────────────────────────────────────────
    st.markdown("**💊 Comorbidities**")
    c_col1, c_col2, c_col3 = st.columns(3)
    with c_col1:
        hypertension = int(c_col1.checkbox("Hypertension", value=bool(defaults.get("hypertension", 0))))
    with c_col2:
        heart_disease = int(c_col2.checkbox("Heart Disease", value=bool(defaults.get("heart_disease", 0))))
    with c_col3:
        diabetes = int(c_col3.checkbox("Diabetes", value=bool(defaults.get("diabetes", 0))))

    # ── Smoking ───────────────────────────────────────────────────────────────
    smoking = st.selectbox(
        "🚬 Smoking History",
        ["never", "former", "current", "unknown"],
        index=["never","former","current","unknown"].index(defaults.get("smoking","never")),
    )

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🔬 Assess Clinical Risk", key="cli_run_btn", type="primary", use_container_width=True)

with right_col:
    st.markdown("#### 🧠 Prediction Results")

    if not run_btn:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">🩺</div>
            <div style="color:#6a8aaa;">
                Fill in the patient profile on the left<br>
                and click <b style="color:#00d4ff;">Assess Risk</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("🔬 Running Clinical MLP inference…"):
            try:
                result = predict_from_clinical(
                    age=age, bmi=bmi, hbA1c_level=hba1c, blood_glucose=glucose,
                    hypertension=hypertension, heart_disease=heart_disease,
                    gender=gender, smoking_history=smoking,
                )
                label      = result["label"]
                confidence = result["confidence"]
                probs      = result["probs"]

                render_prediction_card(
                    label=label, confidence=confidence, probs=probs,
                    model_name="Clinical MLP", show_advice=True,
                )
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()

        st.session_state["cli_result"]   = result
        st.session_state["cli_features"] = {
            "Age (×10)": age / 10,
            "BMI":       bmi,
            "HbA1c (%)": hba1c,
            "Glucose/10": glucose / 10,
            "Hypertension": hypertension,
            "Heart Disease": heart_disease,
        }

# ── Charts ────────────────────────────────────────────────────────────────────
if "cli_result" in st.session_state:
    st.markdown("---")
    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        show_probability_bars(
            st.session_state["cli_result"]["probs"],
            "Clinical Model Probabilities"
        )
    with chart_c2:
        show_feature_bar(
            st.session_state["cli_features"],
            "Patient Health Profile"
        )

# ── Risk Reference ────────────────────────────────────────────────────────────
with st.expander("📋 Clinical Reference Ranges", expanded=False):
    st.markdown("""
    | Marker | Normal | Pre-Diabetic | Diabetic |
    |---|---|---|---|
    | **HbA1c (%)** | < 5.7 | 5.7 – 6.4 | ≥ 6.5 |
    | **Fasting Glucose (mg/dL)** | < 100 | 100 – 125 | ≥ 126 |
    | **BMI (kg/m²)** | 18.5 – 24.9 | 25 – 29.9 | ≥ 30 |
    | **Blood Pressure** | < 120/80 | 120–139/80–89 | ≥ 140/90 |
    """)

render_info_box(
    "⚠️ This tool is designed for <b>research and educational purposes only</b>. "
    "It does not replace professional medical diagnosis. Always consult a qualified healthcare provider.",
    kind="warning",
)
