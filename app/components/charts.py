"""
components/charts.py
---------------------
Streamlit wrappers around visualization.py functions.
Each function calls st.plotly_chart with consistent config.
"""

import streamlit as st
import numpy as np
from utils.visualization import (
    probability_bar_chart,
    model_comparison_radar,
    confusion_matrix_heatmap,
    class_distribution_pie,
    training_curves,
    feature_importance_bar,
    risk_gauge,
    model_probability_comparison,
)

_PLOTLY_CFG = dict(
    displayModeBar=False,
    responsive=True,
)

# ── Chart renderers ───────────────────────────────────────────────────────────

def show_probability_bars(probs: dict, title: str = "Class Probabilities") -> None:
    fig = probability_bar_chart(probs, title)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_model_radar(results: dict) -> None:
    fig = model_comparison_radar(results)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_confusion_matrix(cm: np.ndarray, labels: list = None) -> None:
    fig = confusion_matrix_heatmap(cm, labels)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_class_distribution(counts: dict) -> None:
    fig = class_distribution_pie(counts)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_training_curves(history: dict) -> None:
    fig = training_curves(history)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_feature_bar(features: dict, title: str = "Feature Values") -> None:
    fig = feature_importance_bar(features, title)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_risk_gauge(confidence: float, label: str) -> None:
    fig = risk_gauge(confidence, label)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)


def show_model_comparison(results: dict) -> None:
    fig = model_probability_comparison(results)
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)
