"""Live Predictions page: real-time FastAPI inference trigger, results, and stream."""

from typing import Callable

import pandas as pd
import streamlit as st

from src.pipeline import run_pipeline
from src.recommend import recommend_maintenance
from ui.charts import make_arc_progress_gauge, make_trend_line_chart
from ui.theme import COLORS, render_card_header, render_card_kpi, status_badge


def _classify_risk(probability: float, threshold: float, anomaly_flag: bool) -> tuple[str, str]:
    """Classify machine status into Healthy / At Risk / Critical."""
    if probability >= threshold:
        return "Critical", "critical"
    if anomaly_flag or probability >= threshold * 0.6:
        return "At Risk", "warning"
    return "Healthy", "normal"


def render(
    api_online: bool,
    get_latest_fn: Callable[[int], list],
    predict_api_fn: Callable,
) -> None:
    """Render the Live Predictions page connected to FastAPI and the AI4I pipeline."""
    top_left, top_right = st.columns([1, 1.35], gap="medium")

    # ========================================================
    # LEFT: LIVE PREDICTION INPUT CONTROLS
    # ========================================================
    with top_left:
        with st.container(border=True):
            render_card_header(
                "Run Live Prediction",
                "API Online" if api_online else "API Offline",
                "online" if api_online else "offline",
            )
            st.caption("Submit machine operating parameters to FastAPI (`/predict`) and compute SHAP explanations.")

            with st.form("live_prediction_form"):
                c_id, c_type = st.columns([1.4, 1])
                with c_id:
                    machine_id = st.text_input("Machine ID", value="MACHINE-LIVE-001")
                with c_type:
                    machine_type = st.selectbox("Machine Type", ["L", "M", "H"], index=1)

                in1, in2 = st.columns(2)
                with in1:
                    air_temp = st.number_input("Air Temp (K)", min_value=200.0, max_value=450.0, value=300.0, step=0.5)
                    rot_speed = st.number_input("Rotational Speed (RPM)", min_value=1.0, max_value=5000.0, value=1500.0, step=25.0)
                    tool_wear = st.number_input("Tool Wear (min)", min_value=0.0, max_value=500.0, value=100.0, step=5.0)
                with in2:
                    process_temp = st.number_input("Process Temp (K)", min_value=200.0, max_value=500.0, value=310.0, step=0.5)
                    torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=250.0, value=40.0, step=1.0)

                submitted = st.form_submit_button("Run Prediction", use_container_width=True, type="primary")

            if submitted:
                if not machine_id.strip():
                    st.error("Please provide a valid Machine ID.")
                elif process_temp <= air_temp:
                    st.error("Process temperature must be greater than air temperature.")
                elif not api_online:
                    st.error("FastAPI is offline. Start the API server (`uvicorn src.api:app --port 8001`) first.")
                else:
                    try:
                        with st.spinner("Sending reading to FastAPI and generating explanations..."):
                            api_res = predict_api_fn(
                                machine_id=machine_id.strip(),
                                machine_type=machine_type,
                                air_temp=air_temp,
                                process_temp=process_temp,
                                rotational_speed=rot_speed,
                                torque=torque,
                                tool_wear=tool_wear,
                            )
                            pipeline_res = run_pipeline(
                                machine_id=machine_id.strip(),
                                type_=machine_type,
                                air_temp_k=air_temp,
                                process_temp_k=process_temp,
                                rot_speed_rpm=rot_speed,
                                torque_nm=torque,
                                tool_wear_min=tool_wear,
                            )

                        prob = float(api_res["probability"])
                        thresh = float(api_res["threshold"])
                        a_flag = bool(api_res["anomaly_flag"])
                        a_score = float(api_res["anomaly_score"])

                        pipeline_res["failure_prediction"] = {
                            "probability": prob,
                            "threshold": thresh,
                            "trigger_alert": bool(api_res["trigger_alert"]),
                        }
                        pipeline_res["anomaly_detection"] = {
                            "anomaly_flag": a_flag,
                            "anomaly_score": a_score,
                        }
                        pipeline_res["maintenance"] = recommend_maintenance(
                            probability=prob,
                            anomaly_flag=a_flag,
                            failure_mode=pipeline_res["failure_mode"]["prediction"],
                            threshold=thresh,
                        )
                        pipeline_res["api_response"] = api_res
                        st.session_state["last_result"] = pipeline_res
                        st.success(f"Prediction completed for `{machine_id.strip()}`.")
                    except Exception as err:
                        st.error(f"Live prediction failed: {err}")

    # ========================================================
    # RIGHT: PREDICTION RESULT SUMMARY CARD
    # ========================================================
    with top_right:
        with st.container(border=True):
            result = st.session_state.get("last_result")
            if not result:
                render_card_header("Latest Prediction Result", "Awaiting Run", "neutral")
                fig = make_arc_progress_gauge(0, 0, 100, accent_color="#CBD5E1", height=160)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                render_card_kpi("No prediction run yet", "Submit sensor readings on the left to inspect risk & explanations")
            else:
                fp = result["failure_prediction"]
                anom = result["anomaly_detection"]
                maint = result["maintenance"]
                mode_info = result.get("failure_mode", {})

                prob = float(fp["probability"])
                thresh = float(fp["threshold"])
                risk_label, risk_tone = _classify_risk(prob, thresh, bool(anom["anomaly_flag"]))

                render_card_header(
                    f"Result • {result.get('machine_id', 'Machine')}",
                    risk_label,
                    risk_tone,
                )

                g_col, info_col = st.columns([1, 1.15], gap="small")
                with g_col:
                    gauge_color = (
                        COLORS["red"] if risk_tone == "critical"
                        else (COLORS["amber"] if risk_tone == "warning" else COLORS["green"])
                    )
                    fig = make_arc_progress_gauge(
                        prob * 100.0,
                        0,
                        100,
                        accent_color=gauge_color,
                        height=150,
                    )
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                    render_card_kpi(f"{prob * 100:.2f}%", f"Alert threshold: {thresh * 100:.2f}%")

                with info_col:
                    alert_badge = status_badge(
                        "Alert Triggered" if fp["trigger_alert"] else "Normal Operation",
                        "critical" if fp["trigger_alert"] else "normal",
                    )
                    anom_badge = status_badge(
                        "Anomaly Detected" if anom["anomaly_flag"] else "No Anomaly",
                        "warning" if anom["anomaly_flag"] else "normal",
                    )
                    st.markdown(
                        f'<div style="display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 12px 0;">'
                        f'{alert_badge}{anom_badge}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"**Risk Classification:** {risk_label}  \n"
                        f"**Priority:** `{maint.get('priority', 'NORMAL')}`  \n"
                        f"**Failure Mode:** `{mode_info.get('prediction', 'NONE')}`  \n"
                        f"**Anomaly Score:** `{float(anom['anomaly_score']):.4f}`"
                    )

                st.info(maint.get("recommendation", ""))

                top_feats = (result.get("explanation") or {}).get("top_features") or []
                if top_feats:
                    drivers = ", ".join(
                        f"{item['feature'].replace('_', ' ')} ({float(item['shap_value']):+.3f})"
                        for item in top_feats[:3]
                    )
                    st.caption(f"Top SHAP risk drivers: {drivers}")

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    # ========================================================
    # LIVE API PREDICTION STREAM
    # ========================================================
    with st.container(border=True):
        h_left, h_right = st.columns([3, 1])
        with h_left:
            render_card_header(
                "Live API Prediction Stream",
                "Connected" if api_online else "Offline",
                "online" if api_online else "offline",
            )
        with h_right:
            if st.button("Refresh Stream", key="refresh_live_stream", use_container_width=True):
                st.cache_data.clear()

        if not api_online:
            st.warning("FastAPI is currently offline. Start `uvicorn src.api:app --port 8001` to view live stream records.")
            return

        try:
            records = get_latest_fn(25)
        except Exception as error:
            st.error(f"Unable to fetch live API predictions: {error}")
            return

        if not records:
            st.info("FastAPI is online, but no prediction records have been posted yet.")
            return

        df = pd.DataFrame(records)
        chart_col, table_col = st.columns([1, 1.35], gap="medium")

        with chart_col:
            trend = df.copy()
            trend["prob_pct"] = pd.to_numeric(trend["probability"], errors="coerce") * 100.0
            trend["thresh_pct"] = pd.to_numeric(trend["threshold"], errors="coerce") * 100.0
            x_col = "seq" if "seq" in trend.columns else trend.index
            fig = make_trend_line_chart(
                trend,
                x_col=x_col,
                y_cols=[
                    ("prob_pct", "Failure Prob (%)", COLORS["accent"]),
                    ("thresh_pct", "Alert Threshold (%)", COLORS["red"]),
                ],
                y_title="Probability (%)",
                x_title="Sequence #",
                height=260,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with table_col:
            display_cols = [
                c for c in ["seq", "machine_id", "probability", "threshold", "trigger_alert", "anomaly_flag", "timestamp"]
                if c in df.columns
            ]
            view_df = df[display_cols].iloc[::-1].copy()
            for col in ("probability", "threshold"):
                if col in view_df.columns:
                    view_df[col] = pd.to_numeric(view_df[col], errors="coerce").map(
                        lambda x: f"{x * 100:.3f}%" if pd.notna(x) else "N/A"
                    )
            view_df.rename(
                columns={
                    "seq": "#",
                    "machine_id": "Machine ID",
                    "probability": "Failure Prob.",
                    "threshold": "Threshold",
                    "trigger_alert": "Alert",
                    "anomaly_flag": "Anomaly",
                    "timestamp": "Timestamp (UTC)",
                },
                inplace=True,
            )
            st.dataframe(view_df, use_container_width=True, hide_index=True, height=260)
