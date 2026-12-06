# Predictive Maintenance System

An end-to-end explainable **Predictive Maintenance Platform** combining industrial machine-tool monitoring (**AI4I 2020**), turbofan **Remaining Useful Life (RUL)** quantile forecasting (**NASA C-MAPSS FD001**), and an 8-feature **Vehicle Health** failure prediction module — served through a **FastAPI** inference backend and a modular **Streamlit** dashboard.

---

## Key Capabilities

* **Industrial Failure & Anomaly Detection (AI4I 2020):** XGBoost binary failure probability, Isolation Forest anomaly detection, Random Forest failure-mode classification (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `NONE`), tuned decision threshold, and local SHAP TreeExplainer explanations.
* **NASA C-MAPSS FD001 RUL Monitoring:** Quantile gradient-boosted RUL estimation (`0.1`, `0.5`, `0.9` quantiles) with rolling sensor trend analysis.
* **Vehicle Health Monitoring (8-Feature XGBoost + SHAP):** FastAPI-backed automotive failure prediction across 4 vehicle classes (`bike`, `car`, `bus`, `truck`), mechanic inspection recommendations, session prediction history, risk distribution & probability trend charts, and CSV export.
* **Unified SaaS Dashboard:** 8-page light-theme Streamlit UI (`Overview`, `Live Predictions`, `Machine Monitoring`, `Machine Analysis`, `SHAP Explainability`, `NASA RUL Monitoring`, `Project Status`, and `Vehicle Health`).

---

## Project Structure

```text
.
├── app.py                        # Streamlit entry point & FastAPI client helpers
├── .streamlit/config.toml        # Light theme & sidebar configuration
├── assets/style.css              # Dashboard CSS styling
├── ui/
│   ├── sidebar.py                # Navigation sidebar & compact rail toggle
│   ├── theme.py                  # Shared UI tokens, badges, and card headers
│   ├── charts.py                 # Reusable Plotly gauges, trend lines, and SHAP bars
│   └── pages/                    # Modular pages (overview, live_predictions, vehicle_health, ...)
├── src/
│   ├── config.py                 # Paths, feature lists, thresholds, and API host/port (127.0.0.1:8001)
│   ├── api.py                    # FastAPI app (/health, /predict, /latest) + vehicle router
│   ├── vehicle_api.py            # FastAPI router (/api/vehicle/health, /api/vehicle/predict)
│   ├── vehicle_predict.py        # 8-feature XGBoost inference & SHAP mechanic recommendations
│   ├── vehicle_explain.py        # Global/per-class vehicle SHAP summary generator
│   ├── vehicle_train.py          # Vehicle XGBoost model training script
│   ├── generate_vehicle_dataset.py
│   ├── preprocessing.py, features.py, failure_model.py, anomaly.py, decision.py
│   ├── failure_mode.py, explain.py, recommend.py, pipeline.py
│   └── rul.py, train_rul.py
├── models/                       # Trained industrial, RUL, and vehicle joblib artifacts & thresholds
├── data/                         # Raw & processed AI4I 2020, NASA FD001, and vehicle datasets
├── test_pipeline.py              # Industrial pipeline smoke test
└── requirements.txt
```

---

## Setup

1. Requires **Python 3.11**.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Data Configuration & Model Training

* **AI4I 2020 Data:** Place `ai4i2020.csv` (UCI dataset 601) in `data/raw/`.
* **C-MAPSS FD001 Data:** Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/cmapss/`.

Pre-trained artifacts are included under `models/` and `models/vehicle/`. To retrain from scratch:

```bash
# 1. Industrial AI4I 2020 pipeline
python -m src.preprocessing
python -m src.failure_model
python -m src.anomaly
python -m src.decision
python -m src.failure_mode

# 2. NASA C-MAPSS FD001 RUL model
python -m src.train_rul

# 3. Vehicle Health 8-feature model & SHAP summary
python -m src.generate_vehicle_dataset
python -m src.vehicle_train
python -m src.vehicle_explain
```

---

## Running the Application

Start the FastAPI backend and Streamlit frontend in two terminals from the repository root.

### 1. Start the FastAPI Backend (Port `8001`)
```bash
python -m uvicorn src.api:app --reload --port 8001
```
Available endpoints:
* `GET /` — API status summary
* `GET /health` — Industrial model readiness & active threshold
* `POST /predict` — Industrial failure & anomaly inference
* `GET /latest` — Recent in-memory industrial predictions
* `GET /api/vehicle/health` — Vehicle Health model & threshold readiness
* `POST /api/vehicle/predict` — Vehicle failure probability, risk level, SHAP contributions, and recommendations
* `GET /docs` — Interactive OpenAPI documentation

### 2. Start the Streamlit Dashboard (Port `8501`)
```bash
python -m streamlit run app.py --server.port 8501
```
Open **http://127.0.0.1:8501** in your browser.

---

## Vehicle Health 8-Feature Schema

| Feature | Type / Range | Description |
| :--- | :--- | :--- |
| `vehicle_type` | `bike` (0), `car` (1), `bus` (2), `truck` (3) | Encoded vehicle class |
| `engine_rpm` | `float >= 0` | Engine rotational speed (RPM) |
| `vehicle_speed_kmph` | `float >= 0` | Vehicle speed (km/h) |
| `coolant_temp_c` | `float` | Coolant temperature (°C) |
| `oil_pressure_bar` | `float >= 0` | Engine oil pressure (bar) |
| `battery_voltage_v` | `float >= 0` | Battery / charging bus voltage (V) |
| `engine_load_pct` | `0 <= float <= 100` | Engine torque load (%) |
| `mileage_km` | `float >= 0` | Cumulative odometer distance (km) |

---

## Verification & Testing

```bash
python test_pipeline.py
python -m src.vehicle_predict
```
