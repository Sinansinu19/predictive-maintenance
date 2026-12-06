import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.vehicle_predict import predict_vehicle_failure


router = APIRouter(
    prefix="/api/vehicle",
    tags=["Vehicle Health"]
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "vehicle" / "vehicle_failure_model.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "vehicle" / "threshold.json"


# -----------------------------
# Vehicle Input Validation
# -----------------------------

class VehicleInputs(BaseModel):

    vehicle_type: Literal["bike", "car", "bus", "truck"]

    engine_rpm: float = Field(..., ge=0)
    vehicle_speed_kmph: float = Field(..., ge=0)
    coolant_temp_c: float
    oil_pressure_bar: float = Field(..., ge=0)
    battery_voltage_v: float = Field(..., ge=0)
    engine_load_pct: float = Field(..., ge=0, le=100)
    mileage_km: float = Field(..., ge=0)


# -----------------------------
# Vehicle Prediction Endpoint
# -----------------------------

@router.post("/predict")
def predict_vehicle(data: VehicleInputs):

    try:
        result = predict_vehicle_failure(
            vehicle_type=data.vehicle_type,
            engine_rpm=data.engine_rpm,
            vehicle_speed_kmph=data.vehicle_speed_kmph,
            coolant_temp_c=data.coolant_temp_c,
            oil_pressure_bar=data.oil_pressure_bar,
            battery_voltage_v=data.battery_voltage_v,
            engine_load_pct=data.engine_load_pct,
            mileage_km=data.mileage_km
        )

        return {
            "status": "success",
            "module": "Vehicle Health",
            "prediction": result
        }

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Vehicle prediction failed: {str(e)}"
        )


# -----------------------------
# Vehicle Model Health Endpoint
# -----------------------------

@router.get("/health")
def vehicle_health():

    model_exists = MODEL_PATH.exists()
    threshold_exists = THRESHOLD_PATH.exists()

    threshold = None
    threshold_valid = False

    if threshold_exists:
        try:
            with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
                threshold = float(json.load(f)["threshold"])

            threshold_valid = 0 < threshold < 1

        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            threshold_valid = False

    ready = model_exists and threshold_valid

    return {
        "status": "ok" if ready else "unavailable",
        "module": "Vehicle Health",
        "model_available": model_exists,
        "threshold_available": threshold_valid,
        "threshold": threshold
    }