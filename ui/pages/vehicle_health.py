"""Vehicle Health Monitoring page: isolated 8-feature automotive condition monitoring."""

import pandas as pd
import streamlit as st

from ui.charts import (
    make_arc_progress_gauge,
    make_level_bar_chart,
    make_needle_gauge,
    make_shap_bar_chart,
)
from ui.theme import (
    COLORS,
    render_card_header,
    render_card_kpi,
    render_section_heading,
    status_badge,
)


def _sensor_cards_row(inputs: dict) -> None:
    """Render reference-style telemetry cards for the 7 vehicle sensors + Vehicle Type."""
    vtype = str(inputs.get("vehicle_type", "car")).upper()
    rpm = float(inputs.get("engine_rpm", 2200.0))
    speed = float(inputs.get("vehicle_speed_kmph", 60.0))
    coolant = float(inputs.get("coolant_temp_c", 88.0))
    oil = float(inputs.get("oil_pressure_bar", 2.6))
    batt = float(inputs.get("battery_voltage_v", 14.1))
    load = float(inputs.get("engine_load_pct", 38.0))
    mileage = float(inputs.get("mileage_km", 45000.0))

    # Row 1: Engine RPM, Vehicle Speed, Coolant Temperature
    r1c1, r1c2, r1c3 = st.columns(3, gap="medium")

    with r1c1:
        with st.container(border=True):
            rpm_tone = "critical" if rpm >= 5500 else ("warning" if rpm >= 4000 else "normal")
            rpm_lbl = "Critical" if rpm_tone == "critical" else ("Elevated" if rpm_tone == "warning" else "Normal")
            render_card_header("Engine RPM", rpm_lbl, rpm_tone)
            fig = make_needle_gauge(
                rpm,
                0.0,
                7000.0,
                zones=[(0.0, 4000.0, "#10B981"), (4000.0, 5500.0, "#F59E0B"), (5500.0, 7000.0, "#EF4444")],
                unit="RPM",
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{rpm:,.0f} RPM", "Entered engine speed")

    with r1c2:
        with st.container(border=True):
            spd_tone = "critical" if speed >= 140 else ("warning" if speed >= 110 else "normal")
            spd_lbl = "High Speed" if spd_tone != "normal" else "Within Range"
            render_card_header("Vehicle Speed", spd_lbl, spd_tone)
            fig = make_arc_progress_gauge(
                speed,
                0.0,
                180.0,
                accent_color=COLORS["red"] if spd_tone == "critical" else COLORS["accent"],
                unit=" km/h",
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{speed:.0f} km/h", "Entered road velocity")

    with r1c3:
        with st.container(border=True):
            cool_tone = "critical" if coolant >= 105 else ("warning" if coolant >= 96 else "normal")
            cool_lbl = "Overheat" if cool_tone == "critical" else ("Warm" if cool_tone == "warning" else "Normal")
            render_card_header("Coolant Temperature", cool_lbl, cool_tone)
            fig = make_needle_gauge(
                coolant,
                40.0,
                130.0,
                zones=[(40.0, 95.0, "#10B981"), (95.0, 105.0, "#F59E0B"), (105.0, 130.0, "#EF4444")],
                unit="°C",
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{coolant:.1f} °C", "Thermal operating range")

    # Row 2: Oil Pressure, Battery Voltage, Engine Load
    r2c1, r2c2, r2c3 = st.columns(3, gap="medium")

    with r2c1:
        with st.container(border=True):
            oil_tone = "critical" if oil < 1.2 or oil > 6.5 else ("warning" if oil < 1.8 else "normal")
            oil_lbl = "Out of Range" if oil_tone == "critical" else ("Low" if oil_tone == "warning" else "Within Range")
            render_card_header("Oil Pressure", oil_lbl, oil_tone)
            fig = make_needle_gauge(
                oil,
                0.0,
                7.0,
                zones=[(0.0, 1.5, "#EF4444"), (1.5, 2.0, "#F59E0B"), (2.0, 6.0, "#10B981"), (6.0, 7.0, "#EF4444")],
                unit="bar",
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{oil:.2f} bar", "Lubrication circuit pressure")

    with r2c2:
        with st.container(border=True):
            bat_tone = "critical" if batt < 11.8 or batt > 15.2 else ("warning" if batt < 12.4 else "normal")
            bat_lbl = "Fault" if bat_tone == "critical" else ("Low" if bat_tone == "warning" else "Normal")
            render_card_header("Battery Voltage", bat_lbl, bat_tone)
            fig = make_level_bar_chart(
                batt,
                9.0,
                16.0,
                unit=" V",
                accent_color=COLORS["red"] if bat_tone == "critical" else COLORS["accent"],
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{batt:.2f} V", "Charging & battery bus")

    with r2c3:
        with st.container(border=True):
            load_tone = "critical" if load >= 90 else ("warning" if load >= 75 else "normal")
            load_lbl = "High Load" if load_tone != "normal" else "Normal"
            render_card_header("Engine Load", load_lbl, load_tone)
            fig = make_arc_progress_gauge(
                load,
                0.0,
                100.0,
                accent_color=COLORS["red"] if load_tone == "critical" else (COLORS["amber"] if load_tone == "warning" else COLORS["accent"]),
                unit="%",
                height=125,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{load:.0f}%", "Requested torque load")

    # Row 3: Mileage + Vehicle Type
    r3c1, r3c2 = st.columns([1.5, 1.5], gap="medium")

    with r3c1:
        with st.container(border=True):
            mil_tone = "warning" if mileage >= 150000 else "normal"
            mil_lbl = "High Mileage" if mil_tone == "warning" else "Normal"
            render_card_header("Mileage", mil_lbl, mil_tone)
            fig = make_level_bar_chart(
                min(mileage / 2500.0, 100.0),
                0.0,
                100.0,
                unit="%",
                accent_color=COLORS["amber"] if mil_tone == "warning" else "#7C7FF2",
                height=120,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{mileage:,.0f} km", "Cumulative odometer distance")

    with r3c2:
        with st.container(border=True):
            render_card_header("Vehicle Type", "8-Feature Model", "info")
            st.markdown(
                f'<div style="padding:18px 8px;text-align:center;">'
                f'<div style="display:inline-block;padding:8px 18px;border-radius:999px;'
                f'background:#EEF2FF;color:#4F46E5;font-weight:700;font-size:16px;letter-spacing:0.04em;">'
                f'{vtype}'
                f'</div>'
                f'<div style="margin-top:14px;font-size:12.5px;color:#475569;">'
                f'Supported classes: <b>Bike</b> (0) • <b>Car</b> (1) • <b>Bus</b> (2) • <b>Truck</b> (3)'
                f'</div>'
                f'<div style="margin-top:6px;font-size:11.5px;color:#64748B;">'
                f'Alert threshold configured via <code>models/vehicle/threshold.json</code>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render() -> None:
    """Render the isolated Vehicle Health Monitoring module."""
    st.markdown(
        '<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:10px 14px;'
        'margin-bottom:14px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">'
        '<span style="font-size:12.5px;color:#475569;">Software prediction interface: readings are entered manually or supplied by external telematics; no direct live vehicle sensor bus is attached.</span>'
        f'{status_badge("Manual / Telematics Input", "info")}'
        '</div>',
        unsafe_allow_html=True,
    )

    defaults = st.session_state.get(
        "last_vehicle_inputs",
        {
            "vehicle_type": "car",
            "engine_rpm": 2200.0,
            "vehicle_speed_kmph": 60.0,
            "coolant_temp_c": 88.0,
            "oil_pressure_bar": 2.6,
            "battery_voltage_v": 14.1,
            "engine_load_pct": 38.0,
            "mileage_km": 45000.0,
        },
    )

    # ========================================================
    # VEHICLE TELEMETRY INPUT FORM
    # ========================================================
    with st.container(border=True):
        render_card_header("Vehicle Sensor Input", "8 Model Features", "neutral")

        with st.form("vehicle_health_prediction_form"):
            vehicle_options = ["bike", "car", "bus", "truck"]
            default_vtype = str(defaults.get("vehicle_type", "car")).lower()
            vtype_idx = vehicle_options.index(default_vtype) if default_vtype in vehicle_options else 1

            r0c1, r0c2, r0c3, r0c4 = st.columns(4)
            with r0c1:
                vehicle_type = st.selectbox(
                    "Vehicle Type",
                    vehicle_options,
                    index=vtype_idx,
                    format_func=lambda v: v.title(),
                )
            with r0c2:
                engine_rpm = st.number_input(
                    "Engine RPM",
                    min_value=0.0,
                    value=float(defaults.get("engine_rpm", 2200.0)),
                    step=100.0,
                )
            with r0c3:
                vehicle_speed = st.number_input(
                    "Vehicle Speed (km/h)",
                    min_value=0.0,
                    value=float(defaults.get("vehicle_speed_kmph", 60.0)),
                    step=1.0,
                )
            with r0c4:
                coolant_temp = st.number_input(
                    "Coolant Temp (°C)",
                    min_value=0.0,
                    value=float(defaults.get("coolant_temp_c", 88.0)),
                    step=1.0,
                )

            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            with r1c1:
                oil_pressure = st.number_input(
                    "Oil Pressure (bar)",
                    min_value=0.0,
                    value=float(defaults.get("oil_pressure_bar", 2.6)),
                    step=0.1,
                    format="%.2f",
                )
            with r1c2:
                battery_voltage = st.number_input(
                    "Battery Voltage (V)",
                    min_value=0.0,
                    value=float(defaults.get("battery_voltage_v", 14.1)),
                    step=0.1,
                    format="%.2f",
                )
            with r1c3:
                engine_load = st.number_input(
                    "Engine Load (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(defaults.get("engine_load_pct", 38.0)),
                    step=1.0,
                )
            with r1c4:
                mileage = st.number_input(
                    "Mileage (km)",
                    min_value=0.0,
                    value=float(defaults.get("mileage_km", 45000.0)),
                    step=1000.0,
                )

            submitted = st.form_submit_button("Analyse Vehicle Health", use_container_width=True, type="primary")

    if submitted:
        try:
            from src.vehicle_predict import predict_vehicle_failure

            with st.spinner("Running vehicle XGBoost model and SHAP explainer..."):
                result = predict_vehicle_failure(
                    vehicle_type=vehicle_type,
                    engine_rpm=engine_rpm,
                    vehicle_speed_kmph=vehicle_speed,
                    coolant_temp_c=coolant_temp,
                    oil_pressure_bar=oil_pressure,
                    battery_voltage_v=battery_voltage,
                    engine_load_pct=engine_load,
                    mileage_km=mileage,
                )

            st.session_state["last_vehicle_result"] = result
            st.session_state["last_vehicle_inputs"] = {
                "vehicle_type": vehicle_type,
                "engine_rpm": engine_rpm,
                "vehicle_speed_kmph": vehicle_speed,
                "coolant_temp_c": coolant_temp,
                "oil_pressure_bar": oil_pressure,
                "battery_voltage_v": battery_voltage,
                "engine_load_pct": engine_load,
                "mileage_km": mileage,
            }
            st.success("Vehicle health prediction completed.")
        except Exception as error:
            st.error(f"Vehicle prediction could not be completed: {error}")
            return

    active_inputs = st.session_state.get("last_vehicle_inputs", defaults)
    render_section_heading("Vehicle Sensor Telemetry", "Visual inspection of the 7 entered sensor readings and vehicle class")
    _sensor_cards_row(active_inputs)

    result = st.session_state.get("last_vehicle_result")
    if not result:
        st.info("Adjust the sensor inputs above and click **Analyse Vehicle Health** to compute failure risk, SHAP drivers, and mechanic guidance.")
        return

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    probability = float(result["failure_probability"])
    threshold = float(result["threshold"])
    risk = str(result["risk_level"]).upper()
    predicted = bool(result["failure_predicted"])

    risk_tone = "critical" if (predicted or risk == "HIGH") else ("warning" if risk == "MODERATE" else "normal")
    gauge_col = COLORS["red"] if risk_tone == "critical" else (COLORS["amber"] if risk_tone == "warning" else COLORS["green"])

    res_left, res_right = st.columns([1, 1.35], gap="medium")

    with res_left:
        with st.container(border=True):
            render_card_header("Vehicle Failure Risk", risk, risk_tone)
            fig_prob = make_arc_progress_gauge(
                probability * 100.0,
                0.0,
                100.0,
                accent_color=gauge_col,
                unit="%",
                height=155,
            )
            st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})
            render_card_kpi(f"{probability * 100:.2f}%", f"Configured threshold: {threshold * 100:.1f}%")

            m1, m2 = st.columns(2)
            m1.metric("Failure Prediction", "FAILURE RISK" if predicted else "NORMAL")
            m2.metric("Risk Level", risk)

            if predicted:
                st.error("Failure Risk: probability reached or exceeded the configured threshold.")
            elif risk == "MODERATE":
                st.warning("Moderate Risk: monitor the vehicle and review sensor trends.")
            else:
                st.success("Low Risk: probability is below the configured alert threshold.")

        with st.container(border=True):
            render_card_header("Mechanic Recommendations", "Action Plan", risk_tone)
            for rec in result.get("mechanic_recommendations", []):
                if predicted:
                    st.warning(rec)
                else:
                    st.info(rec)

    with res_right:
        with st.container(border=True):
            render_card_header("Vehicle SHAP Explanation", "Local Feature Impact", "info")
            contributions = result.get("shap_contributions", {})
            if contributions:
                shap_df = pd.DataFrame(
                    [
                        {
                            "Sensor Feature": str(name).replace("_", " ").title(),
                            "SHAP Contribution": float(value),
                        }
                        for name, value in contributions.items()
                    ]
                )
                fig_shap = make_shap_bar_chart(
                    shap_df,
                    feature_col="Sensor Feature",
                    value_col="SHAP Contribution",
                    height=355,
                    x_title="SHAP contribution (model-space impact)",
                )
                st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})
                st.caption(
                    "Positive contributions push the model output toward failure; negative contributions push it away. "
                    "Values are model-space contributions, not percentages."
                )
                with st.expander("View SHAP contribution values"):
                    st.dataframe(
                        shap_df.sort_values("SHAP Contribution", key=lambda s: s.abs(), ascending=False),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("No SHAP contribution data returned by the vehicle model.")

        with st.expander("View complete vehicle prediction output"):
            st.json(result)
