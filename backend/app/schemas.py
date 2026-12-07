"""The shapes of the data going in and out of the API (validated automatically)."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Sensor readings for one machine. The limits only reject impossible numbers."""

    type: Literal["L", "M", "H"] = Field(description="Product quality type")
    air_temperature_k: float = Field(ge=200, le=400, description="Air temperature [K]")
    process_temperature_k: float = Field(ge=200, le=450, description="Process temperature [K]")
    rotational_speed_rpm: float = Field(gt=0, le=10000, description="Rotational speed [rpm]")
    torque_nm: float = Field(ge=0, le=500, description="Torque [Nm]")
    tool_wear_min: float = Field(ge=0, le=1000, description="Tool wear [min]")

    model_config = {
        "json_schema_extra": {
            "example": {
                "type": "M",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500,
                "torque_nm": 40.0,
                "tool_wear_min": 100,
            }
        }
    }


class PredictResponse(BaseModel):
    failure_class: str
    failure_probability: float
    model_version: str
    decision_threshold: float
    warnings: List[str]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
