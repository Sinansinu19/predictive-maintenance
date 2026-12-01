"""Generate a SIMULATED vehicle-health dataset (bike, car, bus, truck).

IMPORTANT (state this in the report and to your guide):
  * This dataset is simulated by the team. It is NOT real vehicle data.
  * Faults are drawn first, then sensor readings are generated from them with
    overlap and noise, so the model learns P(fault | readings), which changes
    smoothly with the inputs.
  * Normal ranges below are our ASSUMPTIONS (typical textbook-level values),
    not measurements. Results show the pipeline works, not real-world accuracy.

Run:  python generate_vehicle_dataset.py
Out:  vehicle_health_dataset.csv   (20,000 rows, seed 42)
"""
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 20_000
OUT_CSV = "vehicle_health_dataset.csv"

TYPES = ["bike", "car", "bus", "truck"]
TYPE_P = [0.20, 0.40, 0.20, 0.20]
# idle rpm, high rpm, max speed km/h, nominal system voltage, max mileage km (all assumptions)
PARAMS = {
    "bike":  dict(idle=1300, hi=10000, vmax=130, volt=12.0, km=80_000),
    "car":   dict(idle=800,  hi=6000,  vmax=150, volt=12.0, km=200_000),
    "bus":   dict(idle=650,  hi=2400,  vmax=90,  volt=24.0, km=500_000),
    "truck": dict(idle=650,  hi=2400,  vmax=90,  volt=24.0, km=600_000),
}
FAULTS = ["none", "overheating", "low_oil_pressure", "battery_issue", "overload"]
FAULT_P = np.array([0.70, 0.08, 0.08, 0.06, 0.08])  # base mix before mileage adjustment


def make_rows(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Create n simulated vehicle records."""
    rows = []
    for _ in range(n):
        vt = rng.choice(TYPES, p=TYPE_P)
        p = PARAMS[vt]
        mileage = rng.uniform(1_000, p["km"])
        # older vehicles are somewhat more likely to be faulty
        w = FAULT_P.copy()
        w[1:] *= 0.6 + 0.8 * (mileage / p["km"])
        w[0] = 1 - w[1:].sum()
        fault = rng.choice(FAULTS, p=w)

        # operating point
        load = float(np.clip(rng.normal(45, 15), 5, 85))
        rpm = p["idle"] + (0.85 * p["hi"] - p["idle"]) * rng.beta(2, 2.5)
        if fault == "overload":
            load = float(np.clip(rng.normal(90, 6), 70, 100))
            rpm = p["hi"] * rng.uniform(0.80, 1.00)
        rpm = float(np.clip(rpm, p["idle"], 1.05 * p["hi"]))

        stationary = rng.random() < 0.10
        speed = 0.0 if stationary else p["vmax"] * (rpm / p["hi"]) * rng.uniform(0.6, 1.15)
        speed = float(np.clip(speed + rng.normal(0, 3), 0, 1.2 * p["vmax"]))

        # coolant temperature (deg C)
        coolant = 88 + 0.08 * (load - 50) + rng.normal(0, 5)
        if fault == "overheating":
            coolant += rng.normal(22, 7)
        elif fault == "overload":
            coolant += rng.normal(9, 4)
        elif fault == "low_oil_pressure":
            coolant += rng.normal(4, 3)

        # oil pressure (bar) rises with rpm
        oil = 1.0 + 3.0 * (rpm / p["hi"]) + rng.normal(0, 0.3)
        if fault == "low_oil_pressure":
            oil *= rng.uniform(0.25, 0.60)
        oil = max(oil, 0.1)

        # battery / charging voltage (V), running engine
        volt = p["volt"] * (14.0 / 12.0) * (1 + rng.normal(0, 0.02))
        if fault == "battery_issue":
            volt = p["volt"] * rng.uniform(0.82, 0.97)

        rows.append((vt, rpm, speed, coolant, oil, volt, load, mileage, fault))
    df = pd.DataFrame(rows, columns=[
        "vehicle_type", "engine_rpm", "vehicle_speed_kmph", "coolant_temp_c",
        "oil_pressure_bar", "battery_voltage_v", "engine_load_pct",
        "mileage_km", "fault_type"])
    df["needs_maintenance"] = (df["fault_type"] != "none").astype(int)
    return df.round({"engine_rpm": 0, "vehicle_speed_kmph": 1, "coolant_temp_c": 1,
                     "oil_pressure_bar": 2, "battery_voltage_v": 2,
                     "engine_load_pct": 1, "mileage_km": 0})


if __name__ == "__main__":
    data = make_rows(np.random.default_rng(SEED), N_ROWS)
    data.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(data)} rows to {OUT_CSV}")
    print(data["vehicle_type"].value_counts().to_string())
    print(data["fault_type"].value_counts().to_string())
    print("needs_maintenance rate:", round(data["needs_maintenance"].mean(), 3))
