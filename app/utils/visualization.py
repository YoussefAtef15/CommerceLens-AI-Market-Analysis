"""
utils/visualization.py
-----------------------
Reusable Plotly-based chart generators with the DiaMeal dark theme.
All functions return plotly.graph_objects.Figure or plotly.express figures.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Theme constants ────────────────────────────────────────────────────────────
BG      = "rgba(0,0,0,0)"
PAPER   = "rgba(0,0,0,0)"
GRID    = "rgba(255,255,255,0.05)"
FONT    = dict(family="Inter, sans-serif", color="#e8f4ff")

COLORS = {
    "safe":      "#00ff9d",
    "risky":     "#ff9a00",
    "dangerous": "#ff3a5c",
    "cyan":      "#00d4ff",
    "blue":      "#1a6dff",
    "purple":    "#9b59b6",
}

LABEL_COLORS = [COLORS["safe"], COLORS["risky"], COLORS["dangerous"]]

# Shared layout template
def _base_layout(**kwargs) -> dict:
    return dict(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=FONT,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(
            bgcolor="rgba(0,10,30,0.7)",
            bordercolor="rgba(0,212,255,0.2)",
            borderwidth=1,
        ),
        **kwargs,
    )


def _style_axes(fig: go.Figure) -> go.Figure:
    """Apply dark grid styling to all axes."""
    axis_style = dict(
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor="rgba(0,212,255,0.2)",
        tickfont=dict(color="#6a8aaa"),
    )
    for ax in ["xaxis", "yaxis", "xaxis2", "yaxis2"]:
        if hasattr(fig.layout, ax):
            fig.layout[ax].update(axis_style)
    return fig


# ── Probability Bar Chart ──────────────────────────────────────────────────────

def probability_bar_chart(probs: dict, title: str = "Class Probabilities") -> go.Figure:
    """
    Horizontal bar chart of [safe, risky, dangerous] probabilities.
    probs: {"safe": 0.7, "risky": 0.2, "dangerous": 0.1}
    """
    labels = ["Safe", "Risky", "Dangerous"]
    values = [probs.get("safe", 0), probs.get("risky", 0), probs.get("dangerous", 0)]
    colors = LABEL_COLORS

    fig = go.Figure(go.Bar(
        y=labels,
        x=values,
        orientation="h",
        marker=dict(
            color=colors,
            opacity=0.85,
        ),
        text=[f"{v*100:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(color="#e8f4ff", size=13, family="Inter"),
        hovertemplate="<b>%{y}</b>: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(title=dict(text=title, font=dict(size=15, color=COLORS["cyan"]))),
        xaxis=dict(range=[0, 1.15], tickformat=".0%", showgrid=True, gridcolor=GRID),
        yaxis=dict(showgrid=False),
        height=240,
    )
    return _style_axes(fig)


# ── Model Comparison Radar Chart ──────────────────────────────────────────────

def model_comparison_radar(results: dict) -> go.Figure:
    """
    Radar chart comparing probability vectors from multiple models.
    results: {"fusion": {...probs}, "image": {...probs}, ...}
    """
    categories  = ["Safe", "Risky", "Dangerous"]
    model_order = ["image", "nutrition", "clinical", "fusion"]
    model_names = {"image": "🖼 Image", "nutrition": "🥗 Nutrition",
                   "clinical": "🩺 Clinical", "fusion": "⚡ Fusion"}
    model_colors = ["#00d4ff", "#00ff9d", "#9b59b6", "#ff9a00"]

    # Convert hex color to rgba for Plotly fill compatibility
    def _hex_to_rgba(hex_color: str, alpha: float = 0.13) -> str:
        h = hex_color.lstrip('#')
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    fig = go.Figure()
    for i, key in enumerate(model_order):
        if key not in results:
            continue
        probs = results[key].get("probs", {})
        vals  = [probs.get("safe", 0), probs.get("risky", 0), probs.get("dangerous", 0)]
        vals_closed = vals + [vals[0]]   # close the polygon
        cats_closed = categories + [categories[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor=_hex_to_rgba(model_colors[i], 0.13),
            line=dict(color=model_colors[i], width=2),
            name=model_names.get(key, key),
            hovertemplate="<b>" + model_names.get(key, key) + "</b><br>%{theta}: %{r:.1%}<extra></extra>",
        ))

    fig.update_layout(
        **_base_layout(title=dict(text="Model Comparison", font=dict(size=15, color=COLORS["cyan"]))),
        polar=dict(
            bgcolor="rgba(0,10,30,0.5)",
            radialaxis=dict(
                visible=True, range=[0, 1],
                tickformat=".0%", gridcolor=GRID,
                linecolor=GRID, tickfont=dict(color="#6a8aaa", size=9),
            ),
            angularaxis=dict(
                linecolor="rgba(0,212,255,0.2)",
                gridcolor=GRID,
                tickfont=dict(color="#e8f4ff", size=11),
            ),
        ),
        height=380,
    )
    return fig


# ── Confusion Matrix Heatmap ───────────────────────────────────────────────────

def confusion_matrix_heatmap(cm: np.ndarray, labels: list = None) -> go.Figure:
    """
    Render a confusion matrix as an annotated heatmap.
    cm: 2D numpy array; labels: list of class names.
    """
    if labels is None:
        labels = ["Safe", "Risky", "Dangerous"]

    # Normalize
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm_norm / row_sums, 0)

    text = [[f"{cm[r,c]}<br>({cm_norm[r,c]:.1%})"
             for c in range(len(labels))]
            for r in range(len(labels))]

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=labels,
        y=labels,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=12, color="#fff"),
        colorscale=[
            [0.0, "#020711"],
            [0.5, "#003366"],
            [1.0, "#00d4ff"],
        ],
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#6a8aaa"),
            outlinewidth=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovertemplate="Actual: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(title=dict(text="Confusion Matrix", font=dict(size=15, color=COLORS["cyan"]))),
        xaxis=dict(title="Predicted", side="bottom"),
        yaxis=dict(title="Actual", autorange="reversed"),
        height=360,
    )
    return _style_axes(fig)


# ── Class Distribution Pie ────────────────────────────────────────────────────

def class_distribution_pie(counts: dict) -> go.Figure:
    """
    Donut chart of dataset class distribution.
    counts: {"safe": 200, "risky": 150, "dangerous": 80}
    """
    labels = list(counts.keys())
    values = list(counts.values())
    disp_labels = [l.capitalize() for l in labels]
    colors = [COLORS.get(l, "#aaa") for l in labels]

    fig = go.Figure(go.Pie(
        labels=disp_labels,
        values=values,
        hole=0.55,
        marker=dict(
            colors=colors,
            line=dict(color="#020711", width=3),
        ),
        textinfo="label+percent",
        textfont=dict(color="#e8f4ff", size=12),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(title=dict(text="Class Distribution", font=dict(size=15, color=COLORS["cyan"]))),
        annotations=[dict(
            text=f"{sum(values)}<br><span style='font-size:10px'>samples</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["cyan"], family="Orbitron"),
        )],
        height=340,
        showlegend=True,
    )
    return fig


# ── Training Curves ────────────────────────────────────────────────────────────

def training_curves(history: dict) -> go.Figure:
    """
    Dual-axis line chart: loss (left axis) and accuracy (right axis).
    history keys: train_loss, val_loss, train_acc, val_acc  (lists)
    """
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Loss", "Accuracy"),
        horizontal_spacing=0.1,
    )

    # Loss
    if "train_loss" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["train_loss"],
            name="Train Loss", line=dict(color=COLORS["cyan"], width=2),
            mode="lines",
        ), row=1, col=1)
    if "val_loss" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["val_loss"],
            name="Val Loss", line=dict(color=COLORS["risky"], width=2, dash="dot"),
            mode="lines",
        ), row=1, col=1)

    # Accuracy
    if "train_acc" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["train_acc"],
            name="Train Acc", line=dict(color=COLORS["safe"], width=2),
            mode="lines",
        ), row=1, col=2)
    if "val_acc" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["val_acc"],
            name="Val Acc", line=dict(color=COLORS["purple"], width=2, dash="dot"),
            mode="lines",
        ), row=1, col=2)

    fig.update_layout(
        **_base_layout(title=dict(text="Training History", font=dict(size=15, color=COLORS["cyan"]))),
        height=320,
    )
    return _style_axes(fig)


# ── Nutrition Feature Gauge ────────────────────────────────────────────────────

def feature_importance_bar(features: dict, title: str = "Feature Values") -> go.Figure:
    """
    Horizontal bar for a dict of {feature_name: value}.
    Used to visualise raw nutrition or clinical input values.
    """
    names  = list(features.keys())
    values = list(features.values())

    # Gradient color from safe → dangerous based on normalized rank
    norm = np.linspace(0, 1, len(values)) if values else []
    bar_colors = [
        f"rgba({int(255*t)},{int(255*(1-t)//1)},{int(50*(1-t))},0.8)"
        for t in norm
    ]

    fig = go.Figure(go.Bar(
        y=names,
        x=values,
        orientation="h",
        marker=dict(color=COLORS["cyan"], opacity=0.75),
        text=[f"{v:.2f}" for v in values],
        textposition="outside",
        textfont=dict(color="#e8f4ff"),
    ))
    fig.update_layout(
        **_base_layout(title=dict(text=title, font=dict(size=15, color=COLORS["cyan"]))),
        height=max(200, 40 * len(names) + 80),
        yaxis=dict(autorange="reversed"),
    )
    return _style_axes(fig)


# ── Risk Gauge ─────────────────────────────────────────────────────────────────

def risk_gauge(confidence: float, label: str) -> go.Figure:
    """
    A semicircular gauge showing the confidence of the predicted risk level.
    """
    color_map = {"safe": COLORS["safe"], "risky": COLORS["risky"], "dangerous": COLORS["dangerous"]}
    color = color_map.get(label, COLORS["cyan"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        number=dict(suffix="%", font=dict(size=28, color=color, family="Orbitron")),
        gauge=dict(
            axis=dict(range=[0, 100], tickfont=dict(color="#6a8aaa", size=10)),
            bar=dict(color=color, thickness=0.6),
            bgcolor="rgba(0,10,30,0.6)",
            bordercolor="rgba(0,212,255,0.2)",
            steps=[
                dict(range=[0, 40],  color="rgba(0,255,157,0.08)"),
                dict(range=[40, 70], color="rgba(255,154,0,0.08)"),
                dict(range=[70, 100],color="rgba(255,58,92,0.08)"),
            ],
            threshold=dict(
                line=dict(color=color, width=3),
                thickness=0.8,
                value=confidence * 100,
            ),
        ),
        title=dict(text=f"Confidence — <b>{label.upper()}</b>",
                   font=dict(size=14, color="#e8f4ff")),
    ))
    fig.update_layout(**_base_layout(height=260))
    return fig


# ── Scatter Comparison ────────────────────────────────────────────────────────

def model_probability_comparison(results: dict) -> go.Figure:
    """
    Grouped bar chart comparing all model probabilities side by side.
    """
    model_names  = [k for k in ["image", "nutrition", "clinical", "fusion"] if k in results]
    class_labels = ["Safe", "Risky", "Dangerous"]
    class_keys   = ["safe", "risky", "dangerous"]

    colors_per_class = [COLORS["safe"], COLORS["risky"], COLORS["dangerous"]]

    fig = go.Figure()
    for ci, (cls_label, cls_key) in enumerate(zip(class_labels, class_keys)):
        vals = [results[m]["probs"].get(cls_key, 0) for m in model_names]
        fig.add_trace(go.Bar(
            name=cls_label,
            x=[m.capitalize() for m in model_names],
            y=vals,
            marker_color=colors_per_class[ci],
            opacity=0.8,
            text=[f"{v:.1%}" for v in vals],
            textposition="outside",
        ))

    fig.update_layout(
        **_base_layout(
            title=dict(text="Model-by-Model Probability Breakdown",
                       font=dict(size=15, color=COLORS["cyan"])),
            barmode="group",
        ),
        yaxis=dict(tickformat=".0%", range=[0, 1.15]),
        height=360,
    )
    return _style_axes(fig)
