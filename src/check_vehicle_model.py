"""Clean hold-out check for the vehicle model. Edit MODEL, then run:  python check_vehicle_model.py
Needs generate_vehicle_dataset.py in the same folder. Uses seed 7 (never used for training)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from generate_vehicle_dataset import make_rows

MODEL = 'models/vehicle/vehicle_failure_model.joblib'           # edit to your saved model
TYPE_MAP = {"bike": 0, "car": 1, "bus": 2, "truck": 3}   # must match training

model = joblib.load(MODEL)
names = getattr(model, "feature_names_in_", None)
if names is None and hasattr(model, "get_booster"):
    names = model.get_booster().feature_names
assert names is not None, "Cannot read feature names: set names = [...] by hand"
names = list(names)
print("model features:", names)
assert not {"fault_type", "needs_maintenance"} & set(names), "LEAKAGE: a label column is a feature!"

test = make_rows(np.random.default_rng(7), 5000)
test["vehicle_type"] = test["vehicle_type"].map(TYPE_MAP)
y = test["needs_maintenance"]
proba = model.predict_proba(test[names])[:, 1]
pred = (proba >= 0.5).astype(int)
print("ROC-AUC:", round(roc_auc_score(y, proba), 3))
print(classification_report(y, pred, digits=3))
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f"confusion matrix  TN={tn} FP={fp} FN={fn} TP={tp}")
print("probability spread  min %.3f  mean %.3f  max %.3f" % (proba.min(), proba.mean(), proba.max()))

base = dict(vehicle_type=1, engine_rpm=2500, vehicle_speed_kmph=60, coolant_temp_c=90,
            oil_pressure_bar=2.0, battery_voltage_v=14.0, engine_load_pct=45, mileage_km=80000)
for label, change in [("normal car", {}), ("coolant 110C", {"coolant_temp_c": 110}),
                      ("oil 0.8 bar", {"oil_pressure_bar": 0.8}), ("battery 11.5V", {"battery_voltage_v": 11.5})]:
    row = pd.DataFrame([{**base, **change}])[names]
    print(f"{label:14s} -> {model.predict_proba(row)[0, 1]:.3f}")
