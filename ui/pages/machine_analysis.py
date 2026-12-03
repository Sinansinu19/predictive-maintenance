"""Machine Analysis page: single-machine diagnostics, sensor trends, and history."""

from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import run_pipeline
from src.recommend import recommend_maintenance
from ui.charts import (
    make_horizontal_bar_chart,
    make_needle_gauge,
    make_trend_line_chart,
)
from ui.theme import COLORS, render_card_header, render_card_kpi, status_badge


def render(
    api_online: bool,
    test_data: pd.DataFrame,
    api_records: list[dict],
    predict_api_fn: Callable,
) -> None:
    """Render the Machine Analysis workspace with interactive Plotly diagnostics."""
    if "analysis_history" not in st.session_state:
        st.session_state["analysis_history"] = []

    form_col, result_col = st.columns([1, 1.3], gap="medium")

    with form_col:
        with st.container(border=True):
            render_card_header(
                "Operating Condition Input",
                "API Connected" if api_online else "API Offline",
                "online" if api_online else "offline",
            )
            st.caption("Evaluate a machine configuration using FastAPI inference and the AI4I SHAP pipeline.")

            with st.form("machine_analysis_form"):
                id_col, type_col = st.columns([1.4, 1])
                with id_col:
                    machine_id = st.text_input("Machine ID", value="MACHINE-001")
                with type_col:
                    machine_type = st.selectbox("Machine Type", ["L", "M", "H"], index=1)

                col1, col2 = st.columns(2)
                with col1:
                    air_temp = st.number_input("Air Temperature (K)", min_value=0.1, value=300.0, step=0.5)
                    process_temp = st.number_input("Process Temperature (K)", min_value=0.1, value=310.0, step=0.5)
                    rotational_speed = st.number_input("Rotational Speed (RPM)", min_value=0.1, value=1500.0, step=25.0)
                with col2:
                    torque = st.number_input("Torque (Nm)", min_value=0.0, value=40.0, step=1.0)
                    tool_wear = st.number_input("Tool Wear (minutes)", min_value=0.0, value=100.0, step=5.0)

                submitted = st.form_submit_button("Analyse Machine", use_container_width=True, type="primary")

            if submitted:
                if not machine_id.strip():
                    st.error("Please enter a valid Machine ID.")
                elif process_temp <= air_temp:
                    st.error("Process temperature must be greater than air temperature.")
                elif not api_online:
                    st.error("FastAPI is offline. Start the API server first.")
                else:
                    try:
                        with st.spinner("Running failure prediction and SHAP explainability..."):
                            api_result = predict_api_fn(
                                machine_id=machine_id.strip(),
                                machine_type=machine_type,
                                air_temp=air_temp,
                                process_temp=process_temp,
                                rotational_speed=rotational_speed,
                                torque=torque,
                                tool_wear=tool_wear,
                            )
                            result = run_pipeline(
                                machine_id=machine_id.strip(),
                                type_=machine_type,
                                air_temp_k=air_temp,
                                process_temp_k=process_temp,
                                rot_speed_rpm=rotational_speed,
                                torque_nm=torque,
                                tool_wear_min=tool_wear,
                            )

                        probability = float(api_result["probability"])
                        threshold = float(api_result["threshold"])
                        anomaly_flag = bool(api_result["anomaly_flag"])
                        anomaly_score = float(api_result["anomaly_score"])

                        result["failure_prediction"] = {
                            "probability": probability,
                            "threshold": threshold,
                            "trigger_alert": bool(api_result["trigger_alert"]),
                        }
                        result["anomaly_detection"] = {
                            "anomaly_flag": anomaly_flag,
                            "anomaly_score": anomaly_score,
                        }
                        result["maintenance"] = recommend_maintenance(
                            probability=probability,
                            anomaly_flag=anomaly_flag,
                            failure_mode=result["failure_mode"]["prediction"],
                            threshold=threshold,
                        )
                        result["api_response"] = api_result

                        st.session_state["last_result"] = result
                        st.session_state["analysis_history"].append(
                            {
                                "Machine ID": result["machine_id"],
                                "Type": machine_type,
                                "Failure Prob (%)": round(probability * 100, 3),
                                "Threshold (%)": round(threshold * 100, 2),
                                "Alert": bool(api_result["trigger_alert"]),
                                "Anomaly": anomaly_flag,
                                "Failure Mode": result["failure_mode"]["prediction"],
                                "Priority": result["maintenance"]["priority"],
                            }
                        )
                        st.success("Machine analysis completed.")
                    except Exception as error:
                        st.error(f"Prediction failed: {error}")

    with result_col:
        result = st.session_state.get("last_result")
        with st.container(border=True):
            if not result:
                render_card_header("Diagnostic Summary", "No Analysis Yet", "neutral")
                st.info("Run Machine Analysis on the left to inspect failure probability, failure mode probabilities, and maintenance guidance.")
            else:
                failure = result["failure_prediction"]
                anomaly = result["anomaly_detection"]
                maintenance = result["maintenance"]
                mode = result["failure_mode"]

                prob_pct = float(failure["probability"]) * 100.0
                thresh_pct = float(failure["threshold"]) * 100.0
                alert_on = bool(failure["trigger_alert"])

                render_card_header(
                    f"Diagnosis • {result.get('machine_id', 'Machine')}",
                    "Critical" if alert_on else ("At Risk" if anomaly["anomaly_flag"] else "Healthy"),
                    "critical" if alert_on else ("warning" if anomaly["anomaly_flag"] else "normal"),
                )

                g1, g2 = st.columns([1, 1.2], gap="small")
                with g1:
                    fig_gauge = make_needle_gauge(
                        prob_pct,
                        0.0,
                        100.0,
                        zones=[
                            (0.0, max(thresh_pct, 4.5), "#10B981"),
                            (max(thresh_pct, 4.5), 40.0, "#F59E0B"),
                            (40.0, 100.0, "#EF4444"),
                        ],
                        unit="%",
                        height=155,
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})
                    render_card_kpi(f"{prob_pct:.2f}%", f"Alert Threshold: {thresh_pct:.2f}%")

                with g2:
                    probs_dict = mode.get("probabilities", {})
                    fig_modes = make_horizontal_bar_chart(
                        list(probs_dict.keys()),
                        list(probs_dict.values()),
                        height=195,
                        x_title="Class Probability",
                        is_pct=True,
                    )
                    st.plotly_chart(fig_modes, use_container_width=True, config={"displayModeBar": False})

                m1, m2, m3 = st.columns(3)
                m1.metric("Failure Mode", str(mode.get("prediction", "NONE")))
                m2.metric("Anomaly Score", f"{float(anomaly['anomaly_score']):.4f}")
                m3.metric("Priority", str(maintenance.get("priority", "NORMAL")))

                if alert_on:
                    st.error(f"Failure Alert Triggered: {maintenance['recommendation']}")
                elif anomaly["anomaly_flag"]:
                    st.warning(f"Anomaly Detected: {maintenance['recommendation']}")
                else:
                    st.success(f"Normal Operation: {maintenance['recommendation']}")

                with st.expander("View complete prediction JSON"):
                    st.json(result)

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    # ========================================================
    # SENSOR TRENDS & PREDICTION HISTORY
    # ========================================================
    trend_col, hist_col = st.columns([1.2, 1], gap="medium")

    with trend_col:
        with st.container(border=True):
            render_card_header("Operating Sensor Trends", "AI4I Baseline", "info")
            if not test_data.empty and {"torque_nm", "rot_speed_rpm", "air_temp_k", "process_temp_k"}.issubset(test_data.columns):
                sensor_choice = st.selectbox(
                    "Inspect Sensor Parameter",
                    ["torque_nm", "rot_speed_rpm", "tool_wear_min", "temp_diff_k", "power_w"],
                    format_func=lambda s: {
                        "torque_nm": "Torque (Nm)",
                        "rot_speed_rpm": "Rotational Speed (RPM)",
                        "tool_wear_min": "Tool Wear (min)",
                        "temp_diff_k": "Temperature Difference (K)",
                        "power_w": "Mechanical Power (W)",
                    }.get(s, s),
                    key="analysis_sensor_select",
                )
                sample = test_data.head(100).reset_index(drop=True).copy()
                sample["Reading"] = sample.index + 1
                if "temp_diff_k" not in sample.columns:
                    sample["temp_diff_k"] = sample["process_temp_k"] - sample["air_temp_k"]
                if "power_w" not in sample.columns:
                    sample["power_w"] = sample["torque_nm"] * sample["rot_speed_rpm"] * 2 * np.pi / 60

                fig_trend = make_trend_line_chart(
                    sample,
                    x_col="Reading",
                    y_cols=[(sensor_choice, sensor_choice.replace("_", " ").title(), COLORS["accent"])],
                    x_title="AI4I Test Record Index",
                    y_title=sensor_choice,
                    height=240,
                )
                # Overlay current analyzed machine value as a horizontal reference line if available
                current_res = st.session_state.get("last_result")
                if current_res:
                    cur_val = (current_res.get("features") or {}).get(sensor_choice) or (current_res.get("inputs") or {}).get(sensor_choice)
                    if cur_val is not None:
                        fig_trend.add_hline(
                            y=float(cur_val),
                            line_dash="dot",
                            line_color=COLORS["accent_rose"],
                            annotation_text=f"Selected Machine ({float(cur_val):.1f})",
                            annotation_position="top left",
                        )
                st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Test dataset unavailable for sensor trend comparison.")

    with hist_col:
        with st.container(border=True):
            session_hist = st.session_state.get("analysis_history", [])
            if session_hist:
                render_card_header("Session Analysis History", f"{len(session_hist)} Runs", "online")
                st.dataframe(pd.DataFrame(session_hist).iloc[::-1], use_container_width=True, hide_index=True, height=280)
            elif api_records:
                render_card_header("API Prediction History", f"{len(api_records)} Records", "online")
                hist_df = pd.DataFrame(api_records)
                cols = [c for c in ["seq", "machine_id", "probability", "trigger_alert", "anomaly_flag"] if c in hist_df.columns]
                view = hist_df[cols].iloc[::-1].copy()
                if "probability" in view.columns:
                    view["probability"] = pd.to_numeric(view["probability"], errors="coerce").map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "N/A")
                st.dataframe(view, use_container_width=True, hide_index=True, height=280)
            else:
                render_card_header("Prediction History", "Empty", "neutral")
                st.info("No analysis runs recorded yet in this session.")
