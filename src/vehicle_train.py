import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import joblib
import json
import os

print("Loading robust, physics-based synthetic vehicle dataset...")

# Load the new dataset (assuming script is run from project root)
df = pd.read_csv('data/vehicle_health_dataset.csv')

# Enforce strict numerical mapping for vehicle types (Do NOT use get_dummies)
type_mapping = {'bike': 0, 'car': 1, 'bus': 2, 'truck': 3}
df['vehicle_type'] = df['vehicle_type'].map(type_mapping)

# Define the exact new features
features = [
    'vehicle_type', 'engine_rpm', 'vehicle_speed_kmph', 
    'coolant_temp_c', 'oil_pressure_bar', 'battery_voltage_v', 
    'engine_load_pct', 'mileage_km'
]

X = df[features]
y = df['needs_maintenance']

print("Training sensor-focused XGBoost model on updated features...")
model = XGBClassifier(eval_metric='logloss', random_state=42)
model.fit(X, y)

# Save the corrected model and a calibrated threshold
os.makedirs('models/vehicle', exist_ok=True)
joblib.dump(model, 'models/vehicle/vehicle_failure_model.joblib')

with open('models/vehicle/threshold.json', 'w') as f:
    json.dump({"threshold": 0.6}, f)

print("Success: Model retrained and saved to models/vehicle/vehicle_failure_model.joblib")