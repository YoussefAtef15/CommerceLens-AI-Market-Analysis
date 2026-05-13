"""
components/prediction_card.py
------------------------------
Reusable HTML/CSS prediction result cards rendered via st.markdown.
"""

import streamlit as st
from typing import Optional


# ── Risk color map ────────────────────────────────────────────────────────────
RISK_EMOJI = {"safe": "✅", "risky": "⚠️", "dangerous": "🚨"}
RISK_COLOR = {"safe": "#00ff9d", "risky": "#ff9a00", "dangerous": "#ff3a5c"}
RISK_BG    = {"safe": "rgba(0,255,157,0.06)", "risky": "rgba(255,154,0,0.06)", "dangerous": "rgba(255,58,92,0.06)"}
RISK_BORDER= {"safe": "rgba(0,255,157,0.4)",  "risky": "rgba(255,154,0,0.4)",  "dangerous": "rgba(255,58,92,0.4)"}

RISK_ADVICE = {
    "safe": [
        "✅ This meal appears suitable for diabetic patients.",
        "🥗 Maintains healthy blood sugar balance.",
        "💊 Continue monitoring portion sizes.",
        "🏃 Pair with regular physical activity.",
    ],
    "risky": [
        "⚠️ This meal may elevate blood glucose levels.",
        "🔍 Consult your dietitian before consuming.",
        "⏰ Consider spreading calories across smaller meals.",
        "💧 Ensure adequate hydration.",
    ],
    "dangerous": [
        "🚨 High risk for blood glucose spikes.",
        "🏥 Not recommended for diabetic patients.",
        "🚫 Avoid or drastically reduce portion size.",
        "👨‍⚕️ Seek professional medical advice immediately.",
    ],
}


def render_prediction_card(
    label: str,
    confidence: float,
    probs: dict,
    model_name: str = "AI Model",
    show_advice: bool = True,
) -> None:
    """
    Render the main prediction result card with:
    - Risk badge
    - Confidence meter
    - Per-class probability bars
    - Medical advice bullets
    """
    label = label.lower()
    color  = RISK_COLOR.get(label, "#00d4ff")
    bg     = RISK_BG.get(label, "rgba(0,212,255,0.06)")
    border = RISK_BORDER.get(label, "rgba(0,212,255,0.4)")
    emoji  = RISK_EMOJI.get(label, "🔬")

    # Header card
    st.markdown(f"""
    <div style="
        background: {bg};
        border: 2px solid {border};
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 0 40px {color}22;
        animation: fadeInUp 0.5s ease;
    ">
        <div style="font-size:3.5rem; line-height:1; margin-bottom:0.5rem;">{emoji}</div>
        <div style="
            font-family: 'Orbitron', sans-serif;
            font-size: 2.2rem;
            font-weight: 900;
            color: {color};
            text-shadow: 0 0 20px {color}80;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        ">{label.upper()}</div>
        <div style="color:#6a8aaa; font-size:0.9rem;">
            {model_name} · Confidence: <span style="color:{color}; font-weight:700;">
            {confidence*100:.1f}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Per-class probability bars
    st.markdown("**Class Probabilities**")
    for cls_name in ["safe", "risky", "dangerous"]:
        prob  = probs.get(cls_name, 0.0)
        c     = RISK_COLOR[cls_name]
        pct   = int(prob * 100)
        fill_class = f"fill-{cls_name}"
        st.markdown(f"""
        <div class="conf-bar-wrap">
            <div class="conf-label">
                <span style="color:{c}; font-weight:600;">{RISK_EMOJI[cls_name]} {cls_name.capitalize()}</span>
                <span style="color:#e8f4ff; font-weight:700;">{prob*100:.1f}%</span>
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill {fill_class}" style="width:{pct}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Medical advice
    if show_advice:
        st.markdown("<br>", unsafe_allow_html=True)
        advice_list = RISK_ADVICE.get(label, [])
        advice_html = "".join(
            f'<li style="padding:0.3rem 0; color:#e8f4ff; border-bottom:1px solid rgba(255,255,255,0.05);">{a}</li>'
            for a in advice_list
        )
        st.markdown(f"""
        <div style="
            background: rgba(0,10,30,0.6);
            border: 1px solid rgba(0,212,255,0.15);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-top: 0.5rem;
        ">
            <div style="font-weight:700; color:#00d4ff; margin-bottom:0.75rem;">
                🩺 Medical Guidance
            </div>
            <ul style="list-style:none; padding:0; margin:0;">
                {advice_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)


def render_mini_card(label: str, confidence: float, model_name: str) -> str:
    """
    Returns an HTML string for a compact prediction card (for comparison grids).
    """
    label  = label.lower()
    color  = RISK_COLOR.get(label, "#00d4ff")
    bg     = RISK_BG.get(label, "rgba(0,212,255,0.06)")
    border = RISK_BORDER.get(label, "rgba(0,212,255,0.4)")
    emoji  = RISK_EMOJI.get(label, "🔬")

    return f"""
    <div style="
        background: {bg};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 0 20px {color}18;
    ">
        <div style="font-size:1.8rem;">{emoji}</div>
        <div style="
            font-family:'Orbitron',sans-serif;
            font-size:1rem;
            font-weight:900;
            color:{color};
            margin:0.25rem 0;
            text-shadow: 0 0 12px {color}60;
        ">{label.upper()}</div>
        <div style="font-size:0.78rem; color:#6a8aaa;">{model_name}</div>
        <div style="
            font-size:1.2rem;
            font-weight:700;
            color:{color};
            margin-top:0.35rem;
        ">{confidence*100:.0f}%</div>
    </div>
    """


def render_metric_row(metrics: dict) -> None:
    """
    Render a row of metric cards.
    metrics: {"Accuracy": "92.3%", "F1": "0.91", ...}
    """
    n = len(metrics)
    if n == 0:
        return
    cols = st.columns(n)
    items = list(metrics.items())
    for col, (key, val) in zip(cols, items):
        col.markdown(f"""
        <div class="metric-card animate-fadeup">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{key}</div>
        </div>
        """, unsafe_allow_html=True)


def render_section_header(icon: str, title: str, subtitle: str = "") -> None:
    """Render a styled section header with icon, title, and optional subtitle."""
    subtitle_html = f'<p style="color:#6a8aaa; margin:0.35rem 0 0; font-size:0.9rem;">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:1rem; margin:1.5rem 0 1rem;">
        <div style="
            font-size:2rem;
            background: rgba(0,212,255,0.1);
            border: 1px solid rgba(0,212,255,0.25);
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
        ">{icon}</div>
        <div>
            <h2 style="margin:0; font-size:1.5rem;">{title}</h2>
            {subtitle_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_info_box(content: str, kind: str = "info") -> None:
    """
    Render a styled info / warning / error box.
    kind: 'info' | 'warning' | 'error' | 'success'
    """
    colors = {
        "info":    ("#00d4ff", "rgba(0,212,255,0.1)"),
        "warning": ("#ff9a00", "rgba(255,154,0,0.1)"),
        "error":   ("#ff3a5c", "rgba(255,58,92,0.1)"),
        "success": ("#00ff9d", "rgba(0,255,157,0.1)"),
    }
    icons  = {"info": "ℹ️", "warning": "⚠️", "error": "🚨", "success": "✅"}
    color, bg = colors.get(kind, colors["info"])
    icon = icons.get(kind, "ℹ️")
    st.markdown(f"""
    <div style="
        background: {bg};
        border-left: 4px solid {color};
        border-radius: 0 12px 12px 0;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0;
        color: #e8f4ff;
        font-size: 0.9rem;
        line-height: 1.6;
    ">
        {icon} {content}
    </div>
    """, unsafe_allow_html=True)
