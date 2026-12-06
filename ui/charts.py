"""Reusable light-theme Plotly charts and gauges matching the SaaS design system."""

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.theme import COLORS


def base_chart_layout(height: int = 260, margin: dict | None = None) -> dict:
    """Return consistent clean white Plotly layout settings."""
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "height": height,
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": COLORS["text_secondary"],
            "size": 11.5,
        },
        "margin": margin or {"l": 38, "r": 16, "t": 20, "b": 32},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11, "color": COLORS["text_muted"]},
        },
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "font": {"color": "#FFFFFF", "size": 11.5},
            "bordercolor": "#0F172A",
        },
    }


def make_spline_card_chart(
    x_values: Sequence,
    y_values: Sequence[float],
    unit: str = "",
    line_color: str = COLORS["accent"],
    fill_color: str = "rgba(91, 92, 230, 0.14)",
    fill: bool = True,
    height: int = 128,
    y_range: list[float] | None = None,
) -> go.Figure:
    """Compact smooth spline line/area chart for sensor & KPI cards."""
    fig = go.Figure()
    hover_unit = f" {unit}".rstrip()
    fig.add_trace(
        go.Scatter(
            x=list(x_values),
            y=list(y_values),
            mode="lines",
            line={"color": line_color, "width": 2.2, "shape": "spline", "smoothing": 1.0},
            fill="tozeroy" if fill else None,
            fillcolor=fill_color if fill else None,
            hovertemplate=f"%{{y:.2f}}{hover_unit}<extra></extra>",
        )
    )
    layout = base_chart_layout(height=height, margin={"l": 34, "r": 8, "t": 8, "b": 22})
    layout.update(
        showlegend=False,
        xaxis={
            "showgrid": False,
            "zeroline": False,
            "showline": False,
            "tickfont": {"size": 9.5, "color": COLORS["text_caption"]},
            "nticks": 5,
        },
        yaxis={
            "showgrid": True,
            "gridcolor": COLORS["grid"],
            "gridwidth": 1,
            "zeroline": False,
            "showline": False,
            "tickfont": {"size": 9.5, "color": COLORS["text_caption"]},
            "nticks": 4,
            "range": y_range,
        },
    )
    fig.update_layout(**layout)
    return fig


def _arc_path(radius: float, start_deg: float, end_deg: float, steps: int = 40) -> str:
    """Build an SVG path string for a circular arc (angles in degrees, 180=left, 0=right)."""
    angles = np.linspace(math.radians(start_deg), math.radians(end_deg), steps)
    pts = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    commands = [f"M {pts[0][0]:.4f} {pts[0][1]:.4f}"]
    commands.extend(f"L {x:.4f} {y:.4f}" for x, y in pts[1:])
    return " ".join(commands)


def make_needle_gauge(
    value: float,
    min_val: float,
    max_val: float,
    zones: list[tuple[float, float, str]] | None = None,
    unit: str = "",
    height: int = 128,
) -> go.Figure:
    """Semicircular multi-zone gauge with needle matching the reference Pressure card."""
    span = max(max_val - min_val, 1e-6)
    clamped = max(min_val, min(max_val, float(value)))

    if zones is None:
        # Default: green (0-60%), amber (60-85%), red (85-100%)
        z1 = min_val + 0.60 * span
        z2 = min_val + 0.85 * span
        zones = [
            (min_val, z1, "#10B981"),
            (z1, z2, "#F59E0B"),
            (z2, max_val, "#EF4444"),
        ]

    shapes = []
    radius = 0.88
    for z_start, z_end, color in zones:
        f0 = max(0.0, min(1.0, (z_start - min_val) / span))
        f1 = max(0.0, min(1.0, (z_end - min_val) / span))
        if f1 <= f0:
            continue
        start_deg = 180.0 - f0 * 180.0
        end_deg = 180.0 - f1 * 180.0
        shapes.append(
            {
                "type": "path",
                "path": _arc_path(radius, start_deg, end_deg, steps=28),
                "line": {"color": color, "width": 10},
            }
        )

    # Needle angle: 180 deg at min_val, 0 deg at max_val
    frac = (clamped - min_val) / span
    theta = math.radians(180.0 - frac * 180.0)
    tip_x = 0.72 * math.cos(theta)
    tip_y = 0.72 * math.sin(theta)
    perp_x = 0.038 * math.cos(theta + math.pi / 2)
    perp_y = 0.038 * math.sin(theta + math.pi / 2)

    needle_path = (
        f"M {perp_x:.4f} {perp_y:.4f} "
        f"L {tip_x:.4f} {tip_y:.4f} "
        f"L {-perp_x:.4f} {-perp_y:.4f} Z"
    )
    shapes.append(
        {
            "type": "path",
            "path": needle_path,
            "fillcolor": "#475569",
            "line": {"color": "#475569", "width": 1},
        }
    )
    shapes.append(
        {
            "type": "circle",
            "x0": -0.065,
            "y0": -0.065,
            "x1": 0.065,
            "y1": 0.065,
            "fillcolor": "#334155",
            "line": {"color": "#FFFFFF", "width": 1.5},
        }
    )

    fig = go.Figure(
        go.Scatter(
            x=[0],
            y=[0.45],
            mode="markers",
            marker={"opacity": 0, "size": 1},
            hovertemplate=f"{clamped:.2f} {unit}".strip() + "<extra></extra>",
        )
    )
    layout = base_chart_layout(height=height, margin={"l": 6, "r": 6, "t": 4, "b": 4})
    layout.update(
        showlegend=False,
        shapes=shapes,
        xaxis={
            "range": [-1.15, 1.15],
            "visible": False,
            "fixedrange": True,
        },
        yaxis={
            "range": [-0.14, 1.06],
            "visible": False,
            "scaleanchor": "x",
            "scaleratio": 1,
            "fixedrange": True,
        },
    )
    fig.update_layout(**layout)
    return fig


def make_arc_progress_gauge(
    value: float,
    min_val: float = 0.0,
    max_val: float = 100.0,
    accent_color: str = COLORS["accent"],
    unit: str = "%",
    height: int = 128,
) -> go.Figure:
    """Clean semicircular progress arc matching the reference Torque card."""
    span = max(max_val - min_val, 1e-6)
    clamped = max(min_val, min(max_val, float(value)))
    frac = (clamped - min_val) / span

    radius = 0.84
    shapes = [
        {
            "type": "path",
            "path": _arc_path(radius, 180.0, 0.0, steps=44),
            "line": {"color": "#EEF2F6", "width": 18},
        }
    ]
    if frac > 0.005:
        end_deg = 180.0 - frac * 180.0
        shapes.append(
            {
                "type": "path",
                "path": _arc_path(radius, 180.0, end_deg, steps=max(8, int(44 * frac))),
                "line": {"color": accent_color, "width": 18},
            }
        )

    fig = go.Figure(
        go.Scatter(
            x=[0],
            y=[0.45],
            mode="markers",
            marker={"opacity": 0, "size": 1},
            hovertemplate=f"{clamped:.1f}{unit}<extra></extra>",
        )
    )
    layout = base_chart_layout(height=height, margin={"l": 6, "r": 6, "t": 4, "b": 4})
    layout.update(
        showlegend=False,
        shapes=shapes,
        xaxis={"range": [-1.15, 1.15], "visible": False, "fixedrange": True},
        yaxis={
            "range": [-0.1, 1.08],
            "visible": False,
            "scaleanchor": "x",
            "scaleratio": 1,
            "fixedrange": True,
        },
    )
    fig.update_layout(**layout)
    return fig


def make_level_bar_chart(
    value: float,
    min_val: float = 0.0,
    max_val: float = 100.0,
    unit: str = "%",
    accent_color: str = "#7C7FF2",
    height: int = 128,
) -> go.Figure:
    """Vertical tank/level gauge bar matching the reference Oil Level card."""
    span = max(max_val - min_val, 1e-6)
    clamped = max(min_val, min(max_val, float(value)))
    pct = ((clamped - min_val) / span) * 100.0

    fig = go.Figure()
    # Background track
    fig.add_trace(
        go.Bar(
            x=["level"],
            y=[100.0],
            width=[0.42],
            marker={"color": "#F1F5F9", "line": {"width": 0}},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Filled level
    fig.add_trace(
        go.Bar(
            x=["level"],
            y=[pct],
            width=[0.42],
            marker={"color": accent_color, "line": {"width": 0}},
            hovertemplate=f"{clamped:.1f} {unit}".strip() + "<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=0.25,
        y=pct,
        text=f"◄ {clamped:.0f}{unit}" if unit == "%" else f"◄ {clamped:.1f}",
        showarrow=False,
        xanchor="left",
        font={"size": 10.5, "color": COLORS["text_secondary"], "family": "Inter, sans-serif"},
    )
    layout = base_chart_layout(height=height, margin={"l": 36, "r": 52, "t": 8, "b": 10})
    layout.update(
        barmode="overlay",
        xaxis={"visible": False, "range": [-0.45, 0.72], "fixedrange": True},
        yaxis={
            "range": [0, 105],
            "tickvals": [20, 40, 60, 80, 100],
            "ticktext": ["20%", "40%", "60%", "80%", "100%"],
            "showgrid": False,
            "zeroline": False,
            "tickfont": {"size": 9.5, "color": COLORS["text_caption"]},
            "fixedrange": True,
        },
    )
    fig.update_layout(**layout)
    return fig


def make_trend_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: Sequence[tuple[str, str, str]],
    y_title: str = "",
    x_title: str = "",
    height: int = 270,
    fill_primary: bool = True,
    show_markers: bool = False,
) -> go.Figure:
    """Multi-series smooth line/area Plotly chart with clean SaaS styling."""
    fig = go.Figure()
    for idx, (col, label, color) in enumerate(y_cols):
        if col not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df[col],
                name=label,
                mode="lines+markers" if show_markers else "lines",
                marker={"size": 7, "color": color} if show_markers else None,
                line={"color": color, "width": 2.2, "shape": "spline", "smoothing": 0.8},
                fill="tozeroy" if (idx == 0 and fill_primary) else None,
                fillcolor="rgba(91, 92, 230, 0.10)" if (idx == 0 and fill_primary) else None,
            )
        )
    layout = base_chart_layout(height=height, margin={"l": 44, "r": 16, "t": 32, "b": 34})
    layout.update(
        hovermode="x unified",
        xaxis={
            "title": x_title,
            "showgrid": False,
            "zeroline": False,
            "tickfont": {"size": 10.5, "color": COLORS["text_muted"]},
            "title_font": {"size": 11, "color": COLORS["text_muted"]},
        },
        yaxis={
            "title": y_title,
            "showgrid": True,
            "gridcolor": COLORS["grid"],
            "zeroline": False,
            "tickfont": {"size": 10.5, "color": COLORS["text_muted"]},
            "title_font": {"size": 11, "color": COLORS["text_muted"]},
        },
    )
    fig.update_layout(**layout)
    return fig


def make_shap_bar_chart(
    df: pd.DataFrame,
    feature_col: str,
    value_col: str,
    height: int = 320,
    x_title: str = "SHAP Contribution (Model Output Space)",
) -> go.Figure:
    """Horizontal diverging SHAP contribution bar chart with clean SaaS colors."""
    ordered = df.copy()
    ordered["__abs"] = ordered[value_col].abs()
    ordered = ordered.sort_values("__abs", ascending=True)
    bar_colors = [
        "#E11D48" if val > 0 else "#5B5CE6"
        for val in ordered[value_col]
    ]

    fig = go.Figure(
        go.Bar(
            x=ordered[value_col],
            y=ordered[feature_col],
            orientation="h",
            marker={"color": bar_colors, "line": {"width": 0}},
            text=[f"{val:+.4f}" for val in ordered[value_col]],
            textposition="outside",
            textfont={"size": 10.5, "color": COLORS["text_secondary"]},
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
        )
    )

    max_abs = float(ordered["__abs"].max()) if not ordered.empty else 0.5
    pad = max(max_abs * 0.28, 0.1)

    layout = base_chart_layout(height=height, margin={"l": 12, "r": 36, "t": 16, "b": 38})
    layout.update(
        showlegend=False,
        xaxis={
            "title": x_title,
            "range": [-(max_abs + pad), max_abs + pad],
            "zeroline": True,
            "zerolinecolor": "#CBD5E1",
            "zerolinewidth": 1.5,
            "showgrid": True,
            "gridcolor": COLORS["grid"],
            "tickfont": {"size": 10.5, "color": COLORS["text_muted"]},
            "title_font": {"size": 11, "color": COLORS["text_muted"]},
        },
        yaxis={
            "showgrid": False,
            "automargin": True,
            "tickfont": {"size": 11.5, "color": COLORS["text_secondary"]},
        },
    )
    fig.update_layout(**layout)
    return fig


def make_horizontal_bar_chart(
    labels: Iterable[str],
    values: Iterable[float],
    height: int = 260,
    x_title: str = "Probability",
    is_pct: bool = True,
) -> go.Figure:
    """Clean horizontal bar chart for failure-mode probabilities."""
    labels_list = list(labels)
    values_list = [float(v) for v in values]
    text_vals = [f"{v * 100:.1f}%" if is_pct else f"{v:.3f}" for v in values_list]

    fig = go.Figure(
        go.Bar(
            x=values_list,
            y=labels_list,
            orientation="h",
            marker={"color": COLORS["accent"], "opacity": 0.9},
            text=text_vals,
            textposition="outside",
            textfont={"size": 11, "color": COLORS["text_secondary"]},
            hovertemplate="<b>%{y}</b>: %{x:.4f}<extra></extra>",
        )
    )
    max_v = max(values_list) if values_list else 1.0
    layout = base_chart_layout(height=height, margin={"l": 10, "r": 36, "t": 12, "b": 34})
    layout.update(
        showlegend=False,
        xaxis={
            "title": x_title,
            "range": [0, max(1.08 if is_pct else max_v * 1.2, max_v * 1.2)],
            "showgrid": True,
            "gridcolor": COLORS["grid"],
            "tickformat": ".0%" if is_pct else None,
            "tickfont": {"size": 10.5, "color": COLORS["text_muted"]},
            "title_font": {"size": 11, "color": COLORS["text_muted"]},
        },
        yaxis={
            "automargin": True,
            "showgrid": False,
            "tickfont": {"size": 11.5, "color": COLORS["text_secondary"]},
        },
    )
    fig.update_layout(**layout)
    return fig


def make_risk_donut_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    height: int = 260,
) -> go.Figure:
    """Clean light-theme donut chart for risk-level counts."""
    color_map = {
        "HIGH": COLORS["red"],
        "MODERATE": COLORS["amber"],
        "LOW": COLORS["green"],
    }
    labels = df[names_col].tolist()
    values = df[values_col].tolist()
    colors = [color_map.get(str(lbl).upper(), COLORS["accent"]) for lbl in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.52,
            marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 2}},
            textinfo="percent+label",
            textfont={"size": 11.5},
            hovertemplate="<b>%{label}</b>: %{value} (%{percent})<extra></extra>",
        )
    )
    layout = base_chart_layout(height=height, margin={"l": 12, "r": 12, "t": 16, "b": 16})
    layout.update(showlegend=True)
    fig.update_layout(**layout)
    return fig
