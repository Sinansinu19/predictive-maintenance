"""NASA C-MAPSS FD001 Remaining Useful Life (RUL) Monitoring page."""

import json
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.rul import build_cycle_features, get_rul_status
from ui.charts import base_chart_layout, make_arc_progress_gauge, make_trend_line_chart
from ui.theme import COLORS, render_card_header, render_card_kpi


def _load_rul_metrics() -> dict:
    metrics_path = config.MODELS_DIR / "rul_metrics.json"
    if not metrics_path.is_file():
        return {}
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render(
    load_artifact_fn: Callable,
    load_data_fn: Callable,
    prepare_features_fn: Callable,
) -> None:
    """Render the NASA C-MAPSS FD001 RUL Monitoring workspace."""
    try:
        artifact = load_artifact_fn()
        test_data = load_data_fn()
        feature_columns = tuple(artifact["feature_columns"])
        engine_features = prepare_features_fn(
            test_data,
            config.RUL_WINDOW,
            feature_columns,
        )
    except Exception as error:
        st.error(f"NASA RUL monitoring error: {error}")
        return

    engines = sorted(engine_features["unit"].unique())
    if not engines:
        st.warning("No engine records available in C-MAPSS FD001 test data.")
        return

    sel_col, info_col = st.columns([1.2, 2.2], gap="medium")
    with sel_col:
        selected_engine = st.selectbox(
            "Select Turbine Engine ID",
            engines,
            format_func=lambda value: f"Engine {int(value)}",
            key="rul_engine_selector",
        )
    with info_col:
        st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
        st.caption(
            f"NASA C-MAPSS FD001 Quantile Gradient Boosting • Rolling Window: {config.RUL_WINDOW} cycles • "
            f"RUL Cap: {int(artifact['rul_cap'])} cycles"
        )

    selected_data = engine_features.loc[engine_features["unit"] == selected_engine]
    if selected_data.empty:
        st.warning("No sensor records available for the selected engine.")
        return

    current_cycle = int(selected_data["cycle"].iloc[0])
    X_engine = selected_data.loc[:, list(feature_columns)]
    models = artifact["models"]
    rul_cap = float(artifact["rul_cap"])

    lower = float(np.clip(models["0.1"].predict(X_engine)[0], 0, rul_cap))
    median = float(np.clip(models["0.5"].predict(X_engine)[0], 0, rul_cap))
    upper = float(np.clip(models["0.9"].predict(X_engine)[0], 0, rul_cap))
    status = get_rul_status(median)

    status_map = {
        "URGENT": ("Urgent", "critical", COLORS["red"], "URGENT: Immediate maintenance attention required."),
        "PLAN_MAINTENANCE": ("Plan Service", "warning", COLORS["amber"], "PLAN MAINTENANCE: Schedule upcoming engine overhaul."),
        "NORMAL": ("Healthy", "normal", COLORS["green"], "NORMAL: Continue routine monitoring."),
    }
    badge_lbl, badge_tone, accent_col, banner_msg = status_map.get(
        status, ("Normal", "neutral", COLORS["accent"], "Routine monitoring.")
    )

    # ========================================================
    # ROW 1: 3-COLUMN RUL MONITORING CARDS
    # ========================================================
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True):
            render_card_header("Predicted Median RUL", badge_lbl, badge_tone)
            fig_rul = make_arc_progress_gauge(
                median,
                0.0,
                rul_cap,
                accent_color=accent_col,
                unit=" cycles",
                height=135,
            )
            st.plotly_chart(fig_rul, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{median:.1f} cycles", f"Engine {int(selected_engine)} (P50 estimate)")

    with c2:
        with st.container(border=True):
            render_card_header("Quantile Uncertainty (P10–P90)", "80% Interval", "info")
            fig_band = go.Figure()
            fig_band.add_trace(
                go.Bar(
                    x=[upper - lower],
                    y=["RUL"],
                    base=[lower],
                    orientation="h",
                    marker={"color": "rgba(91, 92, 230, 0.25)", "line": {"color": COLORS["accent"], "width": 1.5}},
                    width=[0.42],
                    hovertemplate=f"Interval: {lower:.1f} – {upper:.1f} cycles<extra></extra>",
                    showlegend=False,
                )
            )
            fig_band.add_trace(
                go.Scatter(
                    x=[median],
                    y=["RUL"],
                    mode="markers",
                    marker={"color": accent_col, "size": 12, "line": {"color": "#FFFFFF", "width": 2}},
                    hovertemplate=f"Median: {median:.1f} cycles<extra></extra>",
                    showlegend=False,
                )
            )
            layout = base_chart_layout(height=135, margin={"l": 12, "r": 12, "t": 14, "b": 28})
            layout.update(
                xaxis={
                    "range": [0, rul_cap + 5],
                    "showgrid": True,
                    "gridcolor": COLORS["grid"],
                    "tickfont": {"size": 10, "color": COLORS["text_caption"]},
                    "title": {"text": "Cycles Remaining", "font": {"size": 10.5, "color": COLORS["text_muted"]}},
                },
                yaxis={"visible": False},
            )
            fig_band.update_layout(**layout)
            st.plotly_chart(fig_band, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{lower:.1f} – {upper:.1f}", "Lower (P10) to Upper (P90) cycles")

    with c3:
        with st.container(border=True):
            life_used_pct = min(100.0, (current_cycle / max(current_cycle + median, 1.0)) * 100.0)
            render_card_header("Operational Cycle Progress", f"Cycle {current_cycle}", badge_tone)
            fig_cyc = make_arc_progress_gauge(
                life_used_pct,
                0.0,
                100.0,
                accent_color=COLORS["accent"],
                unit="%",
                height=135,
            )
            st.plotly_chart(fig_cyc, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{current_cycle} cycles", f"Estimated {life_used_pct:.1f}% of lifecycle elapsed")

    if status == "URGENT":
        st.error(banner_msg)
    elif status == "PLAN_MAINTENANCE":
        st.warning(banner_msg)
    else:
        st.success(banner_msg)

    # ========================================================
    # ROW 2: ENGINE SENSOR DEGRADATION TREND + FLEET METRICS
    # ========================================================
    engine_raw = test_data.loc[test_data["unit"] == selected_engine].sort_values("cycle").copy()
    engine_rolled = build_cycle_features(engine_raw, window=config.RUL_WINDOW)

    trend_col, meta_col = st.columns([1.45, 1], gap="medium")

    with trend_col:
        with st.container(border=True):
            render_card_header(
                f"Engine {int(selected_engine)} Sensor Degradation History",
                f"{len(engine_rolled)} Cycles",
                "info",
            )
            plot_sensors = [s for s in config.RUL_PLOT_SENSORS if s in engine_rolled.columns]
            selected_sensor = st.selectbox(
                "C-MAPSS Sensor Channel",
                plot_sensors,
                index=0,
                key="rul_sensor_channel",
            )
            roll_col = f"{selected_sensor}_rolling_mean"
            y_series = [(selected_sensor, "Raw Sensor", "#94A3B8")]
            if roll_col in engine_rolled.columns:
                y_series.append((roll_col, f"{config.RUL_WINDOW}-Cycle Rolling Mean", COLORS["accent"]))

            fig_deg = make_trend_line_chart(
                engine_rolled,
                x_col="cycle",
                y_cols=y_series,
                y_title=selected_sensor,
                x_title="Engine Cycle",
                height=260,
                fill_primary=False,
            )
            st.plotly_chart(fig_deg, use_container_width=True, config={"displayModeBar": False})

    with meta_col:
        with st.container(border=True):
            render_card_header("RUL Model Diagnostics", "C-MAPSS FD001", "neutral")
            rul_metrics = _load_rul_metrics()
            if rul_metrics:
                m1, m2 = st.columns(2)
                m1.metric("Test MAE", f"{float(rul_metrics.get('test_mae', 0)):.2f} cyc")
                m2.metric("Test RMSE", f"{float(rul_metrics.get('test_rmse', 0)):.2f} cyc")
                m3, m4 = st.columns(2)
                m3.metric("Val MAE", f"{float(rul_metrics.get('validation_mae', 0)):.2f} cyc")
                m4.metric("Val RMSE", f"{float(rul_metrics.get('validation_rmse', 0)):.2f} cyc")

            st.markdown(
                f"**Urgent Threshold:** `<= {config.RUL_URGENT} cycles`  \n"
                f"**Plan Maintenance:** `<= {config.RUL_PLAN} cycles`  \n"
                f"**Monitored Sensors:** `{', '.join(plot_sensors)}`"
            )
            st.caption("Estimates are produced by NASA C-MAPSS FD001 quantile models and are not guaranteed failure dates.")
