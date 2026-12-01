import json
import os
import joblib
import numpy as np
import pandas as pd
import shap

TYPE_MAP = {"bike": 0, "car": 1, "bus": 2, "truck": 3}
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


def generate_vehicle_shap():
    data_path = "data/vehicle_health_dataset.csv"
    model_path = "models/vehicle/vehicle_failure_model.joblib"
    output_path = "models/vehicle/vehicle_shap_summary.json"

    model = joblib.load(model_path)
    feature_cols = list(getattr(model, "feature_names_in_", FEATURE_COLS))

    df = pd.read_csv(data_path)
    raw_types = df["vehicle_type"].astype(str).str.lower()

    if df["vehicle_type"].dtype == "O":
        df["vehicle_type"] = raw_types.map(TYPE_MAP)

    X = df[feature_cols].astype(float)

    # Sample up to 500 rows per vehicle type (2,000 rows max) for balanced SHAP computation
    sample_indices = []
    for v_name in TYPE_MAP:
        subset = df[raw_types == v_name]
        if not subset.empty:
            sample_indices.append(
                subset.sample(n=min(500, len(subset)), random_state=42).index
            )

    sample_idx = sample_indices[0].union_many(sample_indices[1:]) if hasattr(sample_indices[0], "union_many") else pd.Index(np.concatenate([idx.values for idx in sample_indices]))
    X_sample = X.loc[sample_idx]
    types_sample = raw_types.loc[sample_idx]

    print("Computing SHAP values for multi-vehicle model...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    def summarize(vals):
        mean_abs = np.abs(vals).mean(axis=0)
        return {
            col: round(float(val), 4)
            for col, val in sorted(zip(feature_cols, mean_abs), key=lambda x: x[1], reverse=True)
        }

    summary = {"overall_feature_importance": summarize(shap_values)}
    for v_name in TYPE_MAP:
        mask = types_sample.values == v_name
        if mask.any():
            summary[f"{v_name}_importance"] = summarize(shap_values[mask])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSHAP summary saved to: {output_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    generate_vehicle_shap()