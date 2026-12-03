"""Machine Monitoring page: reference-style industrial sensor card grid."""

import numpy as np
import pandas as pd
import streamlit as st

from ui.charts import (
    make_arc_progress_gauge,
    make_level_bar_chart,
    make_needle_gauge,
    make_spline_card_chart,
)
from ui.theme import COLORS, render_card_header, render_card_kpi, status_badge


def _prepare_monitoring_frame(test_data: pd.DataFrame, api_records: list[dict], source_choice: str) -> tuple[pd.DataFrame, str]:
    """Build sensor DataFrame strictly from real AI4I columns without inventing parameters."""
    if source_choice == "Live API Records" and api_records:
        rows = []
        for rec in api_records:
            inputs = rec.get("inputs") or {}
            air = float(inputs.get("air_temp_k", 0.0))
            proc = float(inputs.get("process_temp_k", 0.0))
            rpm = float(inputs.get("rot_speed_rpm", 0.0))
            trq = float(inputs.get("torque_nm", 0.0))
            wear = float(inputs.get("tool_wear_min", 0.0))
            tdiff = float(rec.get("temp_diff_k", proc - air))
            pwr = float(rec.get("power_w", trq * rpm * 2 * np.pi / 60))
            rows.append(
                {
                    "Reading": rec.get("seq", len(rows) + 1),
                    "air_temp_k": air,
                    "process_temp_k": proc,
                    "temp_diff_k": tdiff,
                    "rot_speed_rpm": rpm,
                    "torque_nm": trq,
                    "power_w": pwr,
                    "tool_wear_min": wear,
                }
            )
        return pd.DataFrame(rows), "Live API"

    df = test_data.copy()
    if not df.empty:
        if "temp_diff_k" not in df.columns and {"process_temp_k", "air_temp_k"}.issubset(df.columns):
            df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
        if "power_w" not in df.columns and {"torque_nm", "rot_speed_rpm"}.issubset(df.columns):
            df["power_w"] = df["torque_nm"] * df["rot_speed_rpm"] * 2 * np.pi / 60
        df = df.reset_index(drop=True)
        df["Reading"] = df.index + 1
    return df, "AI4I Test Dataset"


def _sensor_status(val: float, warn_low: float | None, warn_high: float, crit_high: float, crit_low: float | None = None) -> tuple[str, str]:
    if val >= crit_high or (crit_low is not None and val <= crit_low):
        return "Critical", "critical"
    if val >= warn_high or (warn_low is not None and val <= warn_low):
        return "Warning", "warning"
    return "Normal", "normal"


def render(test_data: pd.DataFrame, api_records: list[dict]) -> None:
    """Render the industrial condition-monitoring card grid modeled on the reference screenshot."""
    sources = ["AI4I Test Dataset (Static)"]
    if api_records:
        sources.insert(0, "Live API Records")

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1, 1.4])
    with ctrl1:
        source_choice = st.selectbox("Telemetry Source", sources, key="mon_source")
    with ctrl2:
        window_size = st.selectbox("Sample Window", [30, 60, 120, 200], index=1, key="mon_window")
    with ctrl3:
        st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
        is_live = source_choice == "Live API Records" and bool(api_records)
        badge = status_badge(
            "Live API Stream" if is_live else "Static AI4I Dataset",
            "online" if is_live else "info",
            with_dot=True,
        )
        st.markdown(f'<div style="display:flex;justify-content:flex-end;">{badge}</div>', unsafe_allow_html=True)

    df, source_tag = _prepare_monitoring_frame(test_data, api_records, source_choice)

    if df.empty:
        st.warning("No industrial sensor records available. Verify `data/processed/test.csv` or post readings to FastAPI.")
        return

    required = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing expected AI4I sensor columns: {missing}")
        return

    view = df.tail(window_size).reset_index(drop=True) if is_live else df.head(window_size).reset_index(drop=True)
    latest = view.iloc[-1]
    x_vals = view["Reading"].tolist()

    # ========================================================
    # ROW 1: AIR TEMP, PROCESS TEMP, TEMP DIFFERENTIAL
    # ========================================================
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True):
            val = float(latest["air_temp_k"])
            lbl, tone = _sensor_status(val, warn_low=294.0, warn_high=303.0, crit_high=305.0, crit_low=292.0)
            render_card_header("Air Temperature", lbl, tone)
            y_vals = view["air_temp_k"].tolist()
            fig = make_spline_card_chart(
                x_vals,
                y_vals,
                unit="K",
                line_color=COLORS["accent_rose"] if tone == "critical" else COLORS["accent"],
                fill=False,
                height=130,
                y_range=[min(y_vals) - 0.8, max(y_vals) + 0.8],
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:.1f} K", f"Mean {view['air_temp_k'].mean():.1f} K ({source_tag})")

    with c2:
        with st.container(border=True):
            val = float(latest["process_temp_k"])
            lbl, tone = _sensor_status(val, warn_low=304.0, warn_high=312.5, crit_high=314.0, crit_low=302.0)
            render_card_header("Process Temperature", lbl, tone)
            y_vals = view["process_temp_k"].tolist()
            fig = make_spline_card_chart(
                x_vals,
                y_vals,
                unit="K",
                line_color=COLORS["accent_rose"],
                fill=False,
                height=130,
                y_range=[min(y_vals) - 0.8, max(y_vals) + 0.8],
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:.1f} K", f"Mean {view['process_temp_k'].mean():.1f} K ({source_tag})")

    with c3:
        with st.container(border=True):
            val = float(latest["temp_diff_k"])
            # Heat dissipation risk when temp_diff_k < 8.6 K
            if val < 8.0:
                lbl, tone = "Critical", "critical"
            elif val < 8.6:
                lbl, tone = "Warning", "warning"
            else:
                lbl, tone = "Within Range", "normal"
            render_card_header("Temperature Difference", lbl, tone)
            fig = make_needle_gauge(
                val,
                5.0,
                15.0,
                zones=[(5.0, 8.0, "#EF4444"), (8.0, 9.0, "#F59E0B"), (9.0, 15.0, "#10B981")],
                unit="K",
                height=130,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:.2f} K", "Process minus Air temp (HDF margin)")

    # ========================================================
    # ROW 2: ROTATIONAL SPEED, TORQUE, MECHANICAL POWER
    # ========================================================
    c4, c5, c6 = st.columns(3, gap="medium")

    with c4:
        with st.container(border=True):
            val = float(latest["rot_speed_rpm"])
            lbl, tone = _sensor_status(val, warn_low=1250.0, warn_high=2100.0, crit_high=2500.0, crit_low=1150.0)
            render_card_header("Rotational Speed", lbl, tone)
            y_vals = view["rot_speed_rpm"].tolist()
            fig = make_spline_card_chart(
                x_vals,
                y_vals,
                unit="RPM",
                line_color=COLORS["accent"],
                fill_color=COLORS["accent_soft"],
                fill=True,
                height=130,
                y_range=[max(0, min(y_vals) - 80), max(y_vals) + 80],
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:,.0f} RPM", f"Mean {view['rot_speed_rpm'].mean():,.0f} RPM ({source_tag})")

    with c5:
        with st.container(border=True):
            val = float(latest["torque_nm"])
            lbl, tone = _sensor_status(val, warn_low=None, warn_high=55.0, crit_high=68.0)
            render_card_header("Torque", lbl, tone)
            arc_color = COLORS["red"] if tone == "critical" else (COLORS["amber"] if tone == "warning" else COLORS["accent"])
            fig = make_arc_progress_gauge(val, 0.0, 85.0, accent_color=arc_color, unit=" Nm", height=130)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:.1f} Nm", f"Mean {view['torque_nm'].mean():.1f} Nm ({source_tag})")

    with c6:
        with st.container(border=True):
            val = float(latest["power_w"])
            # AI4I Power failure window: < 3500 W or > 9000 W
            lbl, tone = _sensor_status(val, warn_low=3800.0, warn_high=8500.0, crit_high=9000.0, crit_low=3500.0)
            render_card_header("Mechanical Power", lbl, tone)
            y_vals = view["power_w"].tolist()
            fig = make_spline_card_chart(
                x_vals,
                y_vals,
                unit="W",
                line_color=COLORS["accent"],
                fill=False,
                height=130,
                y_range=[max(0, min(y_vals) - 300), max(y_vals) + 300],
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:,.0f} W", f"Mean {view['power_w'].mean():,.0f} W (derived)")

    # ========================================================
    # ROW 3: TOOL WEAR LEVEL + SENSOR SUMMARY TABLE
    # ========================================================
    c7, c8 = st.columns([1, 2.05], gap="medium")

    with c7:
        with st.container(border=True):
            val = float(latest["tool_wear_min"])
            lbl, tone = _sensor_status(val, warn_low=None, warn_high=180.0, crit_high=215.0)
            render_card_header("Tool Wear", lbl, tone)
            bar_color = COLORS["red"] if tone == "critical" else (COLORS["amber"] if tone == "warning" else "#7C7FF2")
            fig = make_level_bar_chart(val, 0.0, 260.0, unit=" min", accent_color=bar_color, height=145)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{val:.0f} min", "Service limit reference: 240 min")

    with c8:
        with st.container(border=True):
            render_card_header("Parameter Summary", f"{len(view)} Readings", "neutral")
            summary_rows = []
            specs = [
                ("Air Temperature", "air_temp_k", "K"),
                ("Process Temperature", "process_temp_k", "K"),
                ("Temperature Difference", "temp_diff_k", "K"),
                ("Rotational Speed", "rot_speed_rpm", "RPM"),
                ("Torque", "torque_nm", "Nm"),
                ("Mechanical Power", "power_w", "W"),
                ("Tool Wear", "tool_wear_min", "min"),
            ]
            for name, col, unit in specs:
                s = pd.to_numeric(view[col], errors="coerce").dropna()
                summary_rows.append(
                    {
                        "Sensor Parameter": name,
                        "Current": f"{s.iloc[-1]:.2f} {unit}",
                        "Mean": f"{s.mean():.2f} {unit}",
                        "Min": f"{s.min():.2f} {unit}",
                        "Max": f"{s.max():.2f} {unit}",
                    }
                )
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True, height=230)
