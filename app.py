"""Predictive Maintenance AI — Clean Industrial & Vehicle SaaS Dashboard."""

import joblib
import pandas as pd
import requests
import streamlit as st

from src import config
from src.rul import build_cycle_features
from ui.pages import (
    live_predictions,
    machine_analysis,
    machine_monitoring,
    nasa_rul,
    overview,
    project_status,
    shap_explainability,
    vehicle_health,
)
from ui.sidebar import render_sidebar
from ui.theme import load_css, render_page_topbar


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# FASTAPI CONNECTION HELPERS
# ============================================================

def check_api_status() -> bool:
    """Check whether FastAPI is reachable."""
    try:
        response = requests.get(
            f"http://{config.API_HOST}:{config.API_PORT}/health",
            timeout=2,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def get_latest_api_predictions(limit: int = 10) -> list:
    """Retrieve the latest predictions from FastAPI."""
    response = requests.get(
        f"http://{config.API_HOST}:{config.API_PORT}/latest",
        params={"n": limit},
        timeout=5,
    )
    response.raise_for_status()
    records = response.json()
    if not isinstance(records, list):
        raise ValueError("Unexpected response from API.")
    return records


def get_api_prediction(
    machine_id,
    machine_type,
    air_temp,
    process_temp,
    rotational_speed,
    torque,
    tool_wear,
):
    """Send machine sensor inputs to FastAPI."""
    response = requests.post(
        f"http://{config.API_HOST}:{config.API_PORT}/predict",
        json={
            "machine_id": machine_id,
            "inputs": {
                "type": machine_type,
                "air_temp_k": air_temp,
                "process_temp_k": process_temp,
                "rot_speed_rpm": rotational_speed,
                "torque_nm": torque,
                "tool_wear_min": tool_wear,
            },
            "weather": None,
        },
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data
def load_test_data() -> pd.DataFrame:
    """Load the processed AI4I 2020 test dataset."""
    if not config.TEST_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(config.TEST_PATH)


# ============================================================
# NASA RUL MODEL HELPERS
# ============================================================

@st.cache_resource
def load_rul_artifact():
    """Load the saved NASA C-MAPSS FD001 quantile RUL model bundle."""
    if not config.RUL_MODEL_PATH.exists():
        raise FileNotFoundError(f"RUL model not found: {config.RUL_MODEL_PATH}")

    artifact = joblib.load(config.RUL_MODEL_PATH)
    required_keys = {"models", "feature_columns", "quantiles", "rul_cap"}
    missing = required_keys - set(artifact)
    if missing:
        raise ValueError(f"Missing RUL artifact keys: {missing}")

    required_models = {"0.1", "0.5", "0.9"}
    if not required_models.issubset(artifact["models"]):
        raise ValueError("Required RUL quantile models are missing.")
    return artifact


@st.cache_data
def load_cmapss_test_data():
    """Load NASA C-MAPSS FD001 test sensor readings."""
    test_path = config.CMAPSS_DIR / "test_FD001.txt"
    if not test_path.exists():
        raise FileNotFoundError(f"NASA FD001 test data not found: {test_path}")

    return pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=config.CMAPSS_COLUMNS,
    )


@st.cache_data
def prepare_rul_test_features(data, rolling_window, feature_columns):
    """Compute rolling C-MAPSS features and return the final cycle row per engine."""
    rolling = build_cycle_features(data, window=rolling_window)
    last_cycles = (
        rolling.groupby("unit", sort=True, group_keys=False)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )
    required = list(dict.fromkeys(["unit", "cycle", *feature_columns]))
    missing = [column for column in required if column not in last_cycles]
    if missing:
        raise ValueError(f"Missing RUL features: {missing}")
    return last_cycles[required]


# ============================================================
# PAGE METADATA
# ============================================================

PAGE_SUBTITLES = {
    "Overview": "Condition Monitoring Dashboard • Fleet health, alerts, and recent prediction activity",
    "Live Predictions": "Real-time FastAPI inference, risk classification, and live prediction stream",
    "Machine Monitoring": "AI4I 2020 condition-monitoring sensor telemetry and operational thresholds",
    "Machine Analysis": "Single-machine diagnostic workspace with interactive sensor trends and history",
    "SHAP Explainability": "Local TreeExplainer feature impact and mechanic inspection guidance",
    "NASA RUL Monitoring": "NASA C-MAPSS FD001 quantile remaining useful life and degradation trends",
    "Project Status": "Model artifacts, API connectivity, and evaluation metrics readiness",
    "Vehicle Health": "Automotive 8-feature failure prediction, SHAP explainability, and recommendations",
}


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    load_css()

    api_online = check_api_status()
    selected_page = render_sidebar(api_online=api_online)
    test_data = load_test_data()

    try:
        api_records = get_latest_api_predictions(limit=50) if api_online else []
    except Exception:
        api_records = []

    render_page_topbar(
        title="Condition Monitoring Dashboard" if selected_page == "Overview" else selected_page,
        subtitle=PAGE_SUBTITLES.get(selected_page, "Predictive Maintenance AI"),
        api_online=api_online,
    )

    if selected_page == "Overview":
        overview.render(test_data=test_data, api_records=api_records, api_online=api_online)
    elif selected_page == "Live Predictions":
        live_predictions.render(
            api_online=api_online,
            get_latest_fn=get_latest_api_predictions,
            predict_api_fn=get_api_prediction,
        )
    elif selected_page == "Machine Monitoring":
        machine_monitoring.render(test_data=test_data, api_records=api_records)
    elif selected_page == "Machine Analysis":
        machine_analysis.render(
            api_online=api_online,
            test_data=test_data,
            api_records=api_records,
            predict_api_fn=get_api_prediction,
        )
    elif selected_page == "SHAP Explainability":
        shap_explainability.render(test_data=test_data)
    elif selected_page == "NASA RUL Monitoring":
        nasa_rul.render(
            load_artifact_fn=load_rul_artifact,
            load_data_fn=load_cmapss_test_data,
            prepare_features_fn=prepare_rul_test_features,
        )
    elif selected_page == "Project Status":
        project_status.render(api_online=api_online)
    elif selected_page == "Vehicle Health":
        vehicle_health.render()

    st.markdown(
        '<div class="pm-footer">'
        '<span>Predictive Maintenance AI • AI4I 2020 &amp; NASA C-MAPSS FD001</span>'
        '<span>Explainable ML • FastAPI + Streamlit</span>'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
