# Smart Predictive Maintenance for Industrial Machines and Vehicles

An end-to-end explainable predictive maintenance platform combining **industrial machine-tool monitoring** (AI4I 2020), **turbofan Remaining Useful Life (RUL) forecasting** (NASA C-MAPSS FD001), and an **8-feature Vehicle Health diagnostic module** behind a **FastAPI** inference backend and an 8-page **Streamlit** web dashboard.

---

## Key Capabilities

* **Industrial Failure & Anomaly Detection (AI4I 2020):**
  * Class-weighted **XGBoost** binary failure prediction with cost-calibrated threshold tuning (`0.045` cutoff under `$10,000` downtime vs. `$500` inspection cost).
  * Unsupervised **Isolation Forest** anomaly scoring (`contamination=0.03`) to flag out-of-distribution operating states.
  * **Random Forest** multi-class failure-mode classification (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `NONE`).
  * Local **SHAP `TreeExplainer`** attributions mapped to component inspection guidance.
* **Turbofan RUL Prognostics (NASA C-MAPSS FD001):**
  * **Quantile Gradient Boosting** (`0.1`, `0.5`, `0.9` quantiles) delivering median RUL estimates alongside 80% (`P10`–`P90`) overhaul uncertainty bands (`RUL_CAP=125`, `RUL_WINDOW=5` across 15 informative sensors).
  * Companion **XGBoost** regression benchmark evaluated with engine-grouped splitting (`GroupShuffleSplit`) and the official FD001 test set.
* **Automotive Health Diagnostics (Vehicle Health Module):**
  * 8-feature **XGBoost** classifier across four vehicle classes (`bike`, `car`, `bus`, `truck`) using a team-simulated 20,000-row dataset (`seed=42`).
  * Risk tiering (`LOW`, `MODERATE`, `HIGH` at `0.60` alert threshold), local **SHAP** breakdowns, mechanic inspection checklists, session prediction history, risk distribution charts, and CSV export.
* **Unified Web Dashboard & Container Deployment:**
  * Modular 8-page light-theme Streamlit UI (`Overview`, `Live Predictions`, `Machine Monitoring`, `Machine Analysis`, `SHAP Explainability`, `NASA RUL Monitoring`, `Project Status`, and `Vehicle Health`).
  * Containerized deployment configuration (`Dockerfile.vercel` + `start.sh`) running Uvicorn (`127.0.0.1:8000`) and Streamlit together.

---

## Model Performance Summary

| Domain & Dataset | Model / Configuration | Evaluation Protocol | Observed Metrics |
| :--- | :--- | :--- | :--- |
| **AI4I 2020** (`10,000` rows) | XGBoost Binary Classifier (`scale_pos_weight`) | Held-out test split (`2,000` rows) | `0.8736` PR-AUC; at `0.50`: `0.8462` P / `0.8088` R / `0.8271` F1; at cost-tuned **`0.045`**: `0.5773` P / **`0.8235` R** (`TP=56, FN=12, FP=41, TN=1,891`) |
| **AI4I 2020** (`10,000` rows) | Isolation Forest (`100` trees, `contamination=0.03`) | Held-out test split (`2,000` rows) | Flags `16.18%` of actual machine failures and `2.38%` of normal records |
| **AI4I 2020** (`10,000` rows) | Random Forest (`200` trees, balanced weights) | Valid test split (`1,998` rows) | **`98.95%`** overall accuracy (`PWF`: 1.0000 P/R, `HDF`: 0.9259 P / 0.8621 R, `OSF`: 0.9167 P / 0.7333 R) |
| **NASA C-MAPSS FD001** | XGBoost RUL Regressor (`src/train_rul.py`) | Engine-grouped 80/20 val & official 100-engine test | Val RMSE: **`15.32`** cycles (`10.09` MAE); Official Test RMSE: **`19.79`** cycles (`14.52` MAE) |
| **Vehicle Health** (`20,000` simulated rows) | 8-Feature XGBoost (`threshold=0.60`) | 5-fold stratified CV | **`97.61%`** accuracy, `97.69%` precision, `94.25%` recall, `95.94%` F1, **`0.9927`** ROC-AUC, `0.9890` PR-AUC |

> **Dataset Note:** Both AI4I 2020 and the 20,000-row Vehicle Health dataset (`data/vehicle_health_dataset.csv`) are synthetic/simulated datasets (`src/generate_vehicle_dataset.py` models fault-conditioned sensor distributions using assumed textbook ranges). Vehicle metrics demonstrate end-to-end pipeline behavior rather than real-world fleet telemetry accuracy.

---

## Project Structure

```text
.
├── app.py                        # Streamlit entry point & FastAPI client helpers
├── Dockerfile.vercel             # Python 3.11 slim container build for Vercel deployment
├── start.sh                      # Container entrypoint launching FastAPI (8000) + Streamlit
├── requirements.txt              # Pinned Python dependencies (NumPy 1.26.4, PyArrow 15.0.2, ...)
├── test_pipeline.py              # Industrial pipeline smoke test (NORMAL, HIGH-WEAR, HIGH-LOAD)
├── .streamlit/config.toml        # Light theme & sidebar configuration
├── assets/style.css              # Custom SaaS dashboard CSS styling
├── ui/
│   ├── sidebar.py                # Navigation sidebar & compact rail toggle
│   ├── theme.py                  # Shared UI tokens, status badges, and card headers
│   ├── charts.py                 # Plotly gauges, sparklines, trend charts, and SHAP bars
│   └── pages/
│       ├── overview.py           # Fleet health summary & live API stream KPIs
│       ├── live_predictions.py   # Live FastAPI prediction runner & stream table
│       ├── machine_monitoring.py # AI4I sensor telemetry sparklines & thermal/power gauges
│       ├── machine_analysis.py   # Single-machine diagnostics & failure-mode breakdown
│       ├── shap_explainability.py# Local TreeExplainer SHAP chart & inspection guide
│       ├── nasa_rul.py           # C-MAPSS FD001 quantile RUL & sensor trend view
│       ├── project_status.py     # Model artifacts, datasets, and API readiness
│       └── vehicle_health.py     # 8-feature automotive diagnostics, SHAP, and CSV export
├── src/
│   ├── config.py                 # Paths, feature schemas, thresholds, and API host/port (localhost:8000)
│   ├── api.py                    # FastAPI app (/, /health, /predict, /latest) + vehicle router
│   ├── vehicle_api.py            # FastAPI router (/api/vehicle/health, /api/vehicle/predict)
│   ├── preprocessing.py          # AI4I column normalization, ΔT & power_w features, stratified split
│   ├── features.py               # Feature extraction & single-row inference builder
│   ├── failure_model.py          # Class-weighted XGBoost failure classifier
│   ├── anomaly.py                # Isolation Forest anomaly detector
│   ├── decision.py               # 5-fold CV cost-sensitive threshold tuning ($10,000 vs. $500)
│   ├── failure_mode.py           # Random Forest multi-class failure-mode classifier
│   ├── explain.py                # Industrial SHAP TreeExplainer wrapper
│   ├── recommend.py              # Priority-based maintenance action recommender
│   ├── pipeline.py               # End-to-end single-machine inference pipeline
│   ├── rul.py                    # C-MAPSS FD001 loader, rolling features, quantile GBR & status logic
│   ├── train_rul.py              # C-MAPSS FD001 XGBoost RUL training & test evaluation
│   ├── generate_vehicle_dataset.py # Simulated 20,000-row vehicle health dataset generator
│   ├── vehicle_train.py          # 8-feature vehicle XGBoost training script
│   ├── vehicle_explain.py        # Global and per-class vehicle SHAP importance exporter
│   └── vehicle_predict.py        # Vehicle inference, risk tiering, and mechanic recommendations
├── models/                       # Trained joblib models, thresholds, and metrics JSONs
└── data/                         # Raw & processed AI4I 2020, NASA FD001, and vehicle datasets
```

---

## Local Setup

1. Requires **Python 3.11**.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Running Locally

Start the FastAPI backend and Streamlit frontend in two terminals from the repository root.

### 1. Start the FastAPI Backend (Port `8000`)
```bash
python -m uvicorn src.api:app --reload --port 8000
```
Available endpoints:
* `GET /` — API status summary
* `GET /health` — Industrial model readiness, active threshold (`0.045`), and stored reading count
* `POST /predict` — Industrial failure probability, anomaly flag/score, and derived features (`temp_diff_k`, `power_w`)
* `GET /latest` — Recent in-memory industrial predictions (up to `200` records)
* `GET /api/vehicle/health` — Vehicle Health model & threshold (`0.6`) readiness
* `POST /api/vehicle/predict` — Vehicle failure probability, risk level, SHAP contributions, and mechanic recommendations
* `GET /docs` — Interactive OpenAPI (Swagger) documentation

### 2. Start the Streamlit Dashboard (Port `8501`)
```bash
python -m streamlit run app.py --server.port 8501
```
Open **http://127.0.0.1:8501** in your browser.

---

## Retraining Models from Scratch

Pre-trained artifacts are already committed under `models/` and `models/vehicle/`. To regenerate splits and retrain from raw data (`data/raw/ai4i2020.csv` and `data/raw/cmapss/`):

```bash
# 1. Industrial AI4I 2020 pipeline
python -m src.preprocessing
python -m src.failure_model
python -m src.anomaly
python -m src.decision
python -m src.failure_mode

# 2. NASA C-MAPSS FD001 RUL model
python -m src.rul
python -m src.train_rul

# 3. Vehicle Health 8-feature model & SHAP summary
python -m src.generate_vehicle_dataset
python -m src.vehicle_train
python -m src.vehicle_explain
```

---

## Vehicle Health 8-Feature Schema

| Feature | Type / Range | Description |
| :--- | :--- | :--- |
| `vehicle_type` | `bike` (0), `car` (1), `bus` (2), `truck` (3) | Ordinally encoded vehicle class |
| `engine_rpm` | `float >= 0` | Engine rotational speed (RPM) |
| `vehicle_speed_kmph` | `float >= 0` | Vehicle road speed (km/h) |
| `coolant_temp_c` | `float` | Coolant temperature (°C) |
| `oil_pressure_bar` | `float >= 0` | Engine oil pressure (bar) |
| `battery_voltage_v` | `float >= 0` | Battery / charging bus voltage (V) |
| `engine_load_pct` | `0 <= float <= 100` | Engine torque load (%) |
| `mileage_km` | `float >= 0` | Cumulative odometer distance (km) |

---

## Container Deployment (Vercel)

`Dockerfile.vercel` builds a `python:3.11-slim` image with `libgomp1` (required for XGBoost/LightGBM OpenMP runtime) and runs `start.sh`, which starts FastAPI on `127.0.0.1:8000` and exposes the Streamlit dashboard on `${PORT:-80}`. Note that `requirements.txt` pins `pyarrow==15.0.2` alongside `numpy==1.26.4` for compatibility with `streamlit==1.33.0`.

---

## Verification & Testing

```bash
python test_pipeline.py
python -m src.vehicle_predict
```

---

## Team & Guidance

* **Guided By:** Ms. Ranjitha Rosario
* **Presented By:**
  * Mohammed Sinan K (`4PA24AI040`)
  * Mohammad Raashid K Y (`4PA24AI030`)
  * Mohammed Shawil Hameed Habibullah (`4PA24AI039`)
* **Institution:** Department of Artificial Intelligence and Machine Learning, P.A. College of Engineering, Mangalore 574153, Karnataka, India
