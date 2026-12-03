"""SHAP Explainability page: local feature contributions and inspection guidance."""

import pandas as pd
import streamlit as st

from src.pipeline import run_pipeline
from ui.charts import make_shap_bar_chart
from ui.theme import render_card_header, status_badge

LABELS = {
    "tool_wear_min": "Tool Wear",
    "torque_nm": "Torque",
    "rot_speed_rpm": "Rotational Speed",
    "air_temp_k": "Air Temperature",
    "process_temp_k": "Process Temperature",
    "temp_diff_k": "Temperature Difference",
    "power_w": "Mechanical Power",
    "type_encoded": "Machine Type",
}

FEATURE_INSPECTION = {
    "tool_wear_min": (
        "Cutting tool / tool holder",
        "Inspect the cutting edge and tool holder; compare measured wear with the manufacturer's service limit.",
    ),
    "temp_diff_k": (
        "Cooling and heat-dissipation system",
        "Check coolant level and circulation, filters, pump, ventilation and heat exchanger. Verify both temperature sensors.",
    ),
    "air_temp_k": (
        "Cooling and ventilation system",
        "Check ambient conditions, ventilation openings and the air-temperature sensor.",
    ),
    "process_temp_k": (
        "Process cooling system",
        "Compare process temperature with the approved range; inspect coolant flow, pump, filters and temperature-sensor wiring.",
    ),
    "rot_speed_rpm": (
        "Motor drive / spindle speed system",
        "Compare actual RPM with the commanded setting; check drive settings, speed feedback, belts/couplings and spindle vibration.",
    ),
    "torque_nm": (
        "Mechanical load path / spindle",
        "Compare torque with the normal operating range; check for jamming, excessive cutting load, misalignment and abnormal friction.",
    ),
    "power_w": (
        "Motor and drive system",
        "Compare mechanical power with the normal value for the same operation; inspect overload, drive, bearings and electrical connections.",
    ),
    "type_encoded": (
        "Machine configuration",
        "Verify that the selected machine type matches the actual machine. This is not a physical component fault.",
    ),
}

UNITS = {
    "air_temp_k": "K",
    "process_temp_k": "K",
    "temp_diff_k": "K",
    "rot_speed_rpm": "RPM",
    "torque_nm": "Nm",
    "tool_wear_min": "min",
    "power_w": "W",
}

MODE_NAMES = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
    "NONE": "No specific failure mode identified",
}

MODE_PARTS = {
    "TWF": ("Cutting tool / tool holder", "Inspect cutting-edge wear, chipping and tool-holder condition."),
    "HDF": ("Cooling and heat-dissipation system", "Inspect coolant flow, filters, pump, ventilation and heat exchanger."),
    "PWF": ("Motor, drive and power-transmission system", "Inspect motor/drive operation, power supply, torque and speed feedback."),
    "OSF": ("Tooling and mechanical load path", "Inspect tool wear, excessive load, jamming, spindle and bearings."),
    "RNF": ("No single component can be inferred", "Review machine history, sensor quality, wiring and physical condition."),
}


def render(test_data: pd.DataFrame) -> None:
    """Render local SHAP feature contributions without modifying underlying SHAP logic."""
    result = st.session_state.get("last_result")

    if not result:
        with st.container(border=True):
            render_card_header("No Active Machine Explanation", "Awaiting Prediction", "neutral")
            st.info(
                "Run a prediction on Live Predictions or Machine Analysis, or evaluate a record from "
                "the AI4I test dataset below to compute exact TreeExplainer SHAP values."
            )
            if not test_data.empty:
                sample_idx = st.selectbox(
                    "Select AI4I Test Record to Explain",
                    options=list(range(min(50, len(test_data)))),
                    format_func=lambda idx: (
                        f"Record #{idx + 1} — {test_data.iloc[idx].get('product_id', 'Unit')} "
                        f"(Type {test_data.iloc[idx].get('type', 'M')}, "
                        f"Failure={int(test_data.iloc[idx].get('machine_failure', 0))})"
                    ),
                    key="shap_sample_idx",
                )
                if st.button("Compute SHAP Explanation for Selected Record", type="primary"):
                    row = test_data.iloc[int(sample_idx)]
                    with st.spinner("Computing SHAP feature contributions..."):
                        st.session_state["last_result"] = run_pipeline(
                            machine_id=str(row.get("product_id", f"AI4I-{sample_idx + 1}")),
                            type_=str(row["type"]),
                            air_temp_k=float(row["air_temp_k"]),
                            process_temp_k=float(row["process_temp_k"]),
                            rot_speed_rpm=float(row["rot_speed_rpm"]),
                            torque_nm=float(row["torque_nm"]),
                            tool_wear_min=float(row["tool_wear_min"]),
                        )
                    st.rerun()
        return

    explanation = result.get("explanation") or {}
    all_contrib = explanation.get("feature_contributions") or {}
    top_features = explanation.get("top_features") or []

    # Prefer full feature_contributions when available so positive & negative impacts are both shown
    source_items = (
        [{"feature": k, "shap_value": v} for k, v in all_contrib.items()]
        if all_contrib
        else top_features
    )

    clean_rows = []
    for item in source_items:
        try:
            raw = str(item["feature"])
            value = float(item["shap_value"])
        except (KeyError, TypeError, ValueError):
            continue
        clean_rows.append(
            {
                "feature": raw,
                "label": LABELS.get(raw, raw.replace("_", " ").title()),
                "value": value,
                "abs_value": abs(value),
            }
        )

    if not clean_rows:
        st.warning("SHAP contributions are unavailable for the latest prediction.")
        return

    clean_rows.sort(key=lambda r: r["abs_value"], reverse=True)
    failure = result.get("failure_prediction") or {}
    mode_result = result.get("failure_mode") or {}
    predicted_mode = str(mode_result.get("prediction", "UNKNOWN")).upper()
    probabilities = mode_result.get("probabilities") or {}
    try:
        mode_confidence = float(probabilities.get(predicted_mode))
    except (TypeError, ValueError):
        mode_confidence = None
    try:
        risk_probability = float(failure.get("probability"))
    except (TypeError, ValueError):
        risk_probability = None
    alert = bool(failure.get("trigger_alert", False))
    base_value = explanation.get("base_value")

    # Top Summary Cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric("Explained Machine", str(result.get("machine_id", "Machine")))
    k2.metric("Binary Failure Risk", f"{risk_probability * 100:.2f}%" if risk_probability is not None else "N/A")
    k3.metric("Failure Alert", "TRIGGERED" if alert else "NOT TRIGGERED")
    k4.metric("Failure-Mode Class", predicted_mode)

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)

    # Main SHAP Chart + Positive/Negative Impact Breakdown
    chart_col, detail_col = st.columns([1.35, 1], gap="medium")

    with chart_col:
        with st.container(border=True):
            render_card_header(
                "Feature Impact (SHAP Contributions)",
                "TreeExplainer",
                "info",
            )
            chart_df = pd.DataFrame(
                [{"Feature": row["label"], "SHAP Value": row["value"]} for row in clean_rows]
            )
            fig = make_shap_bar_chart(
                chart_df,
                feature_col="Feature",
                value_col="SHAP Value",
                height=340,
                x_title="SHAP value (red = increases failure risk, indigo = decreases risk)",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            base_note = f"Base value: {float(base_value):.4f} • " if base_value is not None else ""
            st.caption(
                f"{base_note}Positive values push predicted failure risk higher; negative values push it lower. "
                "They represent model influence rather than physical proof of a fault."
            )

    with detail_col:
        with st.container(border=True):
            render_card_header("Risk-Increasing vs. Risk-Reducing Drivers", f"{len(clean_rows)} Features", "neutral")

            pos_rows = [r for r in clean_rows if r["value"] > 0]
            neg_rows = [r for r in clean_rows if r["value"] < 0]

            st.markdown(
                status_badge("Increases Failure Risk", "critical"),
                unsafe_allow_html=True,
            )
            if pos_rows:
                for row in pos_rows[:4]:
                    raw = row["feature"]
                    reading = (result.get("inputs") or {}).get(raw) or (result.get("features") or {}).get(raw)
                    unit = UNITS.get(raw, "")
                    r_txt = f" ({reading:.2f} {unit})".strip() if isinstance(reading, (int, float)) else ""
                    st.markdown(f"- **{row['label']}** `{row['value']:+.4f}`{r_txt}")
            else:
                st.caption("No features pushed failure risk upward.")

            st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
            st.markdown(
                status_badge("Decreases Failure Risk", "info"),
                unsafe_allow_html=True,
            )
            if neg_rows:
                for row in neg_rows[:4]:
                    raw = row["feature"]
                    reading = (result.get("inputs") or {}).get(raw) or (result.get("features") or {}).get(raw)
                    unit = UNITS.get(raw, "")
                    r_txt = f" ({reading:.2f} {unit})".strip() if isinstance(reading, (int, float)) else ""
                    st.markdown(f"- **{row['label']}** `{row['value']:+.4f}`{r_txt}")
            else:
                st.caption("No features reduced predicted risk.")

            with st.expander("Full SHAP feature table"):
                tbl = pd.DataFrame(
                    [
                        {
                            "Feature": r["label"],
                            "SHAP Value": round(r["value"], 5),
                            "Direction": "Increases Risk" if r["value"] > 0 else ("Decreases Risk" if r["value"] < 0 else "Neutral"),
                        }
                        for r in clean_rows
                    ]
                )
                st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    # Fault Assessment and Priority Inspection
    with st.container(border=True):
        render_card_header(
            "Fault Assessment & Priority Inspection",
            "Alert Active" if alert else "Within Threshold",
            "critical" if alert else "normal",
        )

        if alert and predicted_mode == "NONE":
            st.error(
                "HIGH FAILURE RISK — the binary model triggered an alert, but the "
                "failure-mode classifier could not identify a specific failure type."
            )
        elif alert:
            st.warning("Failure alert triggered. The failure-mode label is a model estimate and needs physical verification.")
        elif predicted_mode != "NONE":
            st.info("A failure mode was suggested, but the binary model did not trigger its failure alert.")
        else:
            st.success("No binary failure alert was triggered and no specific failure mode was identified.")

        if predicted_mode in MODE_PARTS:
            component, checks = MODE_PARTS[predicted_mode]
            basis = f"Failure-mode classifier: {MODE_NAMES.get(predicted_mode, predicted_mode)}"
        else:
            candidates = [r for r in clean_rows if r["value"] > 0 and r["feature"] in FEATURE_INSPECTION]
            if not candidates:
                candidates = [r for r in clean_rows if r["feature"] in FEATURE_INSPECTION]
            strongest = max(candidates, key=lambda r: abs(r["value"])) if candidates else None
            if strongest:
                component, checks = FEATURE_INSPECTION[strongest["feature"]]
                basis = "Priority selected from strongest available SHAP feature (inspection lead, not diagnosed fault)."
            else:
                component = "Not identifiable from available model output"
                checks = "Review sensor readings and service history."
                basis = "Insufficient model evidence to identify a subsystem."

        a1, a2 = st.columns(2, gap="medium")
        with a1:
            conf_txt = f" ({mode_confidence * 100:.1f}% confidence)" if mode_confidence is not None else ""
            st.markdown(f"**Predicted Fault Category:** {MODE_NAMES.get(predicted_mode, predicted_mode)} (`{predicted_mode}`){conf_txt}")
            st.markdown(f"**Priority Inspection Area:** {component}")
            st.caption(basis)
        with a2:
            st.markdown(f"**Recommended Mechanic Check:** {checks}")
            st.caption(
                "Binary failure prediction and multiclass failure-mode classification are independent models. "
                "Verify findings with physical inspection before part replacement."
            )
