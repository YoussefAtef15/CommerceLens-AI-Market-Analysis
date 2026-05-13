"""
pages/5_Analytics_Dashboard.py
-------------------------------
Full analytics dashboard: class distribution, confusion matrix,
training curves, dataset statistics, and a random meal explorer.
"""

import sys, os
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st
import pandas as pd
import numpy as np
import random
from pathlib import Path

from components.prediction_card import render_section_header, render_metric_row
from components.metrics import (
    load_metrics, render_model_metrics_table,
    get_confusion_matrix, get_class_distribution, get_training_history,
)
from components.charts import (
    show_class_distribution, show_confusion_matrix,
    show_training_curves, show_feature_bar, show_probability_bars,
)
from utils.visualization import feature_importance_bar

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Analytics · DiaMeal AI", page_icon="📈", layout="wide")

CSS_PATH = Path(APP_DIR) / "styles" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{open(CSS_PATH).read()}</style>", unsafe_allow_html=True)

# ── Load metrics ──────────────────────────────────────────────────────────────
metrics = load_metrics()

# ── Header ────────────────────────────────────────────────────────────────────
render_section_header(
    "📈", "Analytics Dashboard",
    "Dataset statistics, model performance metrics, and training insights."
)

# ── Model Selector ────────────────────────────────────────────────────────────
model_choice = st.selectbox(
    "Select Model to Inspect",
    ["fusion_model", "image_model", "nutrition_model", "clinical_model"],
    format_func=lambda x: {
        "fusion_model":    "◈  Fusion Model",
        "image_model":     "▣  Image Model",
        "nutrition_model": "⊞  Nutrition Model",
        "clinical_model":  "⊕  Clinical Model",
    }[x],
)

# ── Performance Metrics Row ───────────────────────────────────────────────────
st.markdown("### Model Performance")
render_model_metrics_table(metrics, model_choice)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main Charts ───────────────────────────────────────────────────────────────
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.markdown("#### Class Distribution")
    show_class_distribution(get_class_distribution(metrics))

with row1_col2:
    st.markdown("#### Confusion Matrix")
    cm = get_confusion_matrix(metrics, model_choice)
    show_confusion_matrix(cm, labels=["Safe", "Risky", "Dangerous"])

st.markdown("<br>", unsafe_allow_html=True)

# ── Training Curves ───────────────────────────────────────────────────────────
st.markdown("#### Training History")
history = get_training_history(metrics)
show_training_curves(history)

st.markdown("<br>", unsafe_allow_html=True)

# ── Confusion Matrix Breakdown ────────────────────────────────────────────────
with st.expander("Per-Class Performance Breakdown", expanded=False):
    labels = ["Safe", "Risky", "Dangerous"]
    rows = []
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        rows.append({
            "Class": label,
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "Precision": f"{precision:.3f}",
            "Recall":    f"{recall:.3f}",
            "F1 Score":  f"{f1:.3f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Dataset Statistics ────────────────────────────────────────────────────────
st.markdown("### Dataset Statistics")

DATA_PATH = Path(APP_DIR).parent / "data" / "Diabetic Meal Nutrition Dataset.csv"

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    df_num = df[["calories","carbs","fat","protein","sugar","fiber","sodium"]].apply(pd.to_numeric, errors="coerce")

    # Summary stats
    stats_cols = st.columns(4)
    stats_items = [
        ("Total Meals", str(len(df))),
        ("Unique Labels", str(df["label"].nunique()) if "label" in df.columns else "3"),
        ("Avg Calories", f"{df_num['calories'].mean():.0f} kcal"),
        ("Avg Carbs",    f"{df_num['carbs'].mean():.1f} g"),
    ]
    for col, (label, val) in zip(stats_cols, stats_items):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Nutritional stat chart
    mean_vals = df_num.mean().to_dict()
    mean_scaled = {k: (v / 100 if k in ["calories","sodium"] else v) for k, v in mean_vals.items()}
    import plotly.graph_objects as go
    show_feature_bar(mean_scaled, "Average Nutritional Values per Meal (calories & sodium ÷ 100)")

    # Data table
    st.markdown("#### Full Dataset Preview")
    display_cols = ["meal_name","calories","carbs","fat","protein","label"]
    available = [c for c in display_cols if c in df.columns]
    st.dataframe(df[available].dropna(subset=["calories"]).reset_index(drop=True),
                 use_container_width=True, height=340)

else:
    st.info("Nutrition dataset CSV not found at `data/Diabetic Meal Nutrition Dataset.csv`.")

st.markdown("<br>", unsafe_allow_html=True)

# ── Random Meal Explorer ──────────────────────────────────────────────────────
st.markdown("### Random Meal Explorer")

if DATA_PATH.exists():
    if st.button("Show Random Meal", use_container_width=True, key="rand_meal_btn"):
        df_valid = df.dropna(subset=["calories","carbs","fat","protein"])
        meal = df_valid.sample(1).iloc[0]
        label_lower = str(meal.get("label", "safe")).lower()
        risk_color = {"safe": "#00ff9d", "risky": "#ff9a00", "dangerous": "#ff3a5c"}.get(label_lower, "#00d4ff")
        risk_badge  = {"safe": "SAFE", "risky": "RISKY", "dangerous": "DANGEROUS"}.get(label_lower, "UNKNOWN")

        mc1, mc2 = st.columns([1, 2])
        with mc1:
            # Safely cast img_path — the column may contain NaN (float) for missing entries
            raw_path = meal.get("image_path", None)
            img_path = str(raw_path).strip() if (raw_path is not None and str(raw_path) not in ("", "nan", "None")) else ""
            img_shown = False
            if img_path:
                local_img = Path(APP_DIR).parent / "data" / "images" / label_lower / Path(img_path).name
                if local_img.exists():
                    from PIL import Image as PILImage
                    img = PILImage.open(local_img).convert("RGB")
                    st.image(img, caption=meal.get("meal_name", ""), use_container_width=True)
                    img_shown = True
            if not img_shown:
                # Professional fallback: colored badge instead of large emoji
                st.markdown(f"""
                <div style='
                    background: rgba({','.join(str(int(risk_color[i:i+2],16)) for i in (1,3,5))},0.1);
                    border: 2px solid {risk_color}44;
                    border-radius: 16px;
                    height: 180px;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                    color: {risk_color};
                    font-family: Orbitron, sans-serif;
                    font-size: 1.1rem;
                    font-weight: 700;
                    letter-spacing: 0.12em;
                '>
                    <div style="font-size:2.5rem; margin-bottom:0.5rem;">◈</div>
                    No Image
                </div>""", unsafe_allow_html=True)

        with mc2:
            st.markdown(f"""
            <div class="glass-card">
                <h3 style="color:#00d4ff; margin-top:0;">{meal.get('meal_name','Unknown Meal')}</h3>
                <span style="
                    background: rgba({','.join(str(int(risk_color[i:i+2],16)) for i in (1,3,5))},0.12);
                    color:{risk_color};
                    border:1px solid {risk_color}66;
                    padding:0.2rem 0.9rem;
                    border-radius:50px;
                    font-size:0.82rem;
                    font-weight:700;
                    letter-spacing:0.08em;
                ">{risk_badge}</span>
                <br><br>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem; margin-top:0.5rem; font-size:0.9rem;">
                    <div><span style="color:#6a8aaa;">Calories</span>&nbsp; <b>{meal.get('calories','—')}</b> kcal</div>
                    <div><span style="color:#6a8aaa;">Carbs</span>&nbsp;&nbsp;&nbsp; <b>{meal.get('carbs','—')}</b> g</div>
                    <div><span style="color:#6a8aaa;">Fat</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>{meal.get('fat','—')}</b> g</div>
                    <div><span style="color:#6a8aaa;">Protein</span>&nbsp; <b>{meal.get('protein','—')}</b> g</div>
                    <div><span style="color:#6a8aaa;">Sugar</span>&nbsp;&nbsp;&nbsp; <b>{meal.get('sugar','—')}</b> g</div>
                    <div><span style="color:#6a8aaa;">Fiber</span>&nbsp;&nbsp;&nbsp; <b>{meal.get('fiber','—')}</b> g</div>
                    <div><span style="color:#6a8aaa;">Sodium</span>&nbsp;&nbsp; <b>{meal.get('sodium','—')}</b> mg</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("Dataset not available for Meal Explorer.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:1.5rem; color:#6a8aaa; font-size:0.8rem; border-top:1px solid rgba(0,212,255,0.1); margin-top:2rem;">
    DiaMeal AI Analytics &nbsp;·&nbsp; All metrics computed on held-out test set
</div>
""", unsafe_allow_html=True)
