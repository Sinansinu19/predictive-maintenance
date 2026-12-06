import json
from pathlib import Path

import joblib
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VEHICLE_MODEL_PATH = PROJECT_ROOT / "models" / "vehicle" / "vehicle_failure_model.joblib"
VEHICLE_THRESHOLD_PATH = PROJECT_ROOT / "models" / "vehicle" / "threshold.json"

TYPE_MAP = {"bike": 0, "car": 1, "bus": 2, "truck": 3}
REVERSE_TYPE_MAP = {v: k for k, v in TYPE_MAP.items()}
FEATURE_COLS = [
    "vehicle_type",
    "engine_rpm",
    "vehicle_speed_kmph",
    "coolant_temp_c",
    "oil_pressure_bar",
    "battery_voltage_v",
    "engine_load_pct",
    "mileage_km",
]


def _encode_vehicle_type(vehicle_type):
    if isinstance(vehicle_type, str):
        key = vehicle_type.strip().lower()
        if key not in TYPE_MAP:
            raise ValueError(f"Unsupported vehicle_type '{vehicle_type}'. Expected one of {list(TYPE_MAP.keys())}.")
        return TYPE_MAP[key], key
    code = int(vehicle_type)
    if code not in REVERSE_TYPE_MAP:
        raise ValueError(f"Unsupported vehicle_type code '{vehicle_type}'. Expected 0, 1, 2, or 3.")
    return code, REVERSE_TYPE_MAP[code]


def predict_vehicle_failure(
    vehicle_type,
    engine_rpm,
    vehicle_speed_kmph,
    coolant_temp_c,
    oil_pressure_bar,
    battery_voltage_v,
    engine_load_pct,
    mileage_km,
):
    if not VEHICLE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Vehicle model file not found: {VEHICLE_MODEL_PATH}")
    if not VEHICLE_THRESHOLD_PATH.is_file():
        raise FileNotFoundError(f"Vehicle threshold file not found: {VEHICLE_THRESHOLD_PATH}")

    model = joblib.load(VEHICLE_MODEL_PATH)
    with open(VEHICLE_THRESHOLD_PATH, "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    type_code, type_label = _encode_vehicle_type(vehicle_type)

    input_data = {
        "vehicle_type": [type_code],
        "engine_rpm": [float(engine_rpm)],
        "vehicle_speed_kmph": [float(vehicle_speed_kmph)],
        "coolant_temp_c": [float(coolant_temp_c)],
        "oil_pressure_bar": [float(oil_pressure_bar)],
        "battery_voltage_v": [float(battery_voltage_v)],
        "engine_load_pct": [float(engine_load_pct)],
        "mileage_km": [float(mileage_km)],
    }

    features = list(getattr(model, "feature_names_in_", FEATURE_COLS))
    df = pd.DataFrame(input_data)[features]

    # Run inference
    prob = float(model.predict_proba(df)[0][1])
    is_failure = bool(prob >= threshold)

    risk_level = "LOW"
    if prob > 0.35:
        risk_level = "MODERATE"
    if prob >= threshold:
        risk_level = "HIGH"

    # Generate SHAP explainability
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(df)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    contributions = dict(zip(features, shap_vals[0]))

    # Translate positive SHAP drivers into mechanic recommendations
    recommendations = []
    if is_failure:
        if contributions.get("coolant_temp_c", 0) > 0.15:
            recommendations.append("Coolant temperature is elevated. Inspect radiator, thermostat, water pump, and coolant levels.")
        if contributions.get("oil_pressure_bar", 0) > 0.15:
            recommendations.append("Oil pressure is outside safe operating range. Check engine oil level, oil filter, and oil pump.")
        if contributions.get("battery_voltage_v", 0) > 0.15:
            recommendations.append("Battery/charging voltage anomaly detected. Test battery health, alternator output, and wiring harness.")
        if contributions.get("engine_load_pct", 0) > 0.15:
            recommendations.append("Sustained high engine load detected. Inspect air intake filter, fuel delivery, and drivetrain drag.")
        if contributions.get("engine_rpm", 0) > 0.15:
            recommendations.append("Engine RPM is contributing to failure risk. Inspect throttle body and transmission shift points.")
        if contributions.get("vehicle_speed_kmph", 0) > 0.15:
            recommendations.append("Operating speed is high for current sensor state. Advise speed regulation and brake inspection.")
        if contributions.get("mileage_km", 0) > 0.15:
            recommendations.append("High cumulative mileage detected. Schedule preventive wear-and-tear service for belts and seals.")
        if not recommendations:
            recommendations.append("Combined sensor readings indicate component degradation. Perform a full diagnostic scan.")
    else:
        recommendations.append("All vehicle sensors are within normal operating ranges. No immediate maintenance required.")

    return {
        "vehicle_type": type_label,
        "vehicle_type_code": type_code,
        "failure_probability": round(prob, 4),
        "threshold": threshold,
        "failure_predicted": is_failure,
        "risk_level": risk_level,
        "shap_contributions": {k: round(float(v), 4) for k, v in contributions.items()},
        "mechanic_recommendations": recommendations,
    }


if __name__ == "__main__":
    print("--- Normal Car Test ---")
    print(json.dumps(predict_vehicle_failure("car", 2200, 60, 88.0, 2.6, 14.1, 38.0, 45000), indent=2))

    print("\n--- Overheating Car Test ---")
    print(json.dumps(predict_vehicle_failure("car", 3200, 75, 112.0, 2.4, 14.0, 65.0, 45000), indent=2))