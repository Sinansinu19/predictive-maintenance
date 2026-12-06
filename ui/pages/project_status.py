"""Project Status page: live system readiness, model artifacts, and validation metrics."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config
from ui.theme import render_card_header, status_badge


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render(api_online: bool, vehicle_api_status: dict | None = None) -> None:
    """Render component readiness and model performance summaries."""
    vehicle_model_path = config.MODELS_DIR / "vehicle" / "vehicle_failure_model.joblib"
    vehicle_metrics_path = config.MODELS_DIR / "vehicle" / "vehicle_metrics.json"
    vehicle_endpoint_ok = bool(vehicle_api_status and vehicle_api_status.get("status") == "ok")

    checks = [
        ("AI4I 2020 Raw Dataset", config.AI4I_PATH.is_file(), str(config.AI4I_PATH.name)),
        ("AI4I Processed Test Set", config.TEST_PATH.is_file(), str(config.TEST_PATH.name)),
        ("Binary Failure Model (XGBoost)", config.FAILURE_MODEL_PATH.is_file(), str(config.FAILURE_MODEL_PATH.name)),
        ("Anomaly Detection Model", config.ANOMALY_MODEL_PATH.is_file(), str(config.ANOMALY_MODEL_PATH.name)),
        ("Failure Mode Classifier (RF)", config.FAILURE_MODE_MODEL_PATH.is_file(), str(config.FAILURE_MODE_MODEL_PATH.name)),
        ("SHAP Explainability Engine", config.FAILURE_MODEL_PATH.is_file(), "src/explain.py"),
        ("NASA FD001 RUL Quantile Models", config.RUL_MODEL_PATH.is_file(), str(config.RUL_MODEL_PATH.name)),
        ("Vehicle Health XGBoost Model", vehicle_model_path.is_file(), "models/vehicle/vehicle_failure_model.joblib"),
        ("FastAPI Inference Server", api_online, f"http://{config.API_HOST}:{config.API_PORT}"),
        ("Vehicle Health API Endpoint", vehicle_endpoint_ok, "/api/vehicle/health"),
    ]

    ready_count = sum(1 for _, ok, _ in checks if ok)

    c1, c2, c3 = st.columns(3, gap="medium")
    c1.metric("Active Components", f"{ready_count} / {len(checks)}")
    c2.metric("FastAPI Backend", "Online" if api_online else "Offline")
    c3.metric("Industrial Alert Threshold", f"{_read_json(config.THRESHOLD_PATH).get('threshold', 0.045) * 100:.2f}%")

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.25, 1], gap="medium")

    with left:
        with st.container(border=True):
            render_card_header(
                "System Component Readiness",
                f"{ready_count}/{len(checks)} Ready",
                "normal" if ready_count == len(checks) else "warning",
            )
            df = pd.DataFrame(
                [
                    {
                        "Component": name,
                        "Status": "Ready" if ok else "Offline / Missing",
                        "Artifact / Endpoint": ref,
                    }
                    for name, ok, ref in checks
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True, height=350)

    with right:
        with st.container(border=True):
            render_card_header("AI4I Model Evaluation", "metrics.json", "info")
            ai4i_m = _read_json(config.MODELS_DIR / "metrics.json")
            tuned = ai4i_m.get("test_metrics_at_tuned_threshold", {})
            if tuned:
                m1, m2 = st.columns(2)
                m1.metric("PR-AUC", f"{float(tuned.get('pr_auc', 0)):.4f}")
                m2.metric("5-Fold Mean F1", f"{float(ai4i_m.get('mean_cv_f1', 0)):.4f}")
                m3, m4 = st.columns(2)
                m3.metric("Recall @ Tuned", f"{float(tuned.get('recall', 0)) * 100:.1f}%")
                m4.metric("Precision @ Tuned", f"{float(tuned.get('precision', 0)) * 100:.1f}%")
            else:
                st.caption("AI4I evaluation metrics unavailable.")

        with st.container(border=True):
            render_card_header("NASA RUL & Vehicle Metrics", "Saved Artifacts", "neutral")
            rul_m = _read_json(config.MODELS_DIR / "rul_metrics.json")
            veh_m = _read_json(vehicle_metrics_path)
            if rul_m:
                st.markdown(
                    f"**NASA FD001 RUL:** Test MAE `{float(rul_m.get('test_mae', 0)):.2f}` cycles • "
                    f"Test RMSE `{float(rul_m.get('test_rmse', 0)):.2f}` cycles"
                )
            if veh_m:
                badge = status_badge("Vehicle Ready", "normal")
                st.markdown(f"**Vehicle Model:** {badge}", unsafe_allow_html=True)
                st.json(veh_m)
