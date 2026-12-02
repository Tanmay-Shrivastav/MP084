"""FastAPI prediction service for MP084 Hostel Mess Food Waste."""

from __future__ import annotations

import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, Field


FEATURE_COLUMNS = [
    "students_registered",
    "attendance_pct",
    "menu_rating",
    "temp_c",
    "cooked_kg",
    "plate_size_cm",
    "meal",
    "hostel",
]


class JsonFormatter(logging.Formatter):
    """Format log records as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("mp084.api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


logger = _configure_logger()


class PredictionRequest(BaseModel):
    """Input schema matching the 8-feature model contract and validation rules."""

    students_registered: int = Field(..., le=2500)
    attendance_pct: float
    menu_rating: float
    temp_c: float = Field(..., ge=4)
    cooked_kg: float
    plate_size_cm: float
    meal: str
    hostel: str


class PredictionResponse(BaseModel):
    """Prediction response schema."""

    prediction: float


@lru_cache(maxsize=1)
def load_model(params_path: str = "params.yaml") -> Any:
    """Load and cache the self-contained scikit-learn Pipeline."""
    model_path = Path("models/model.joblib")
    cfg_path = Path(params_path)
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        model_path = Path(params["model"]["joblib_path"])
    return joblib.load(model_path)


app = FastAPI(title="MP084 Hostel Mess Food Waste API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict waste_kg for a single meal record and emit 1 JSON log line to stdout."""
    model = load_model()
    input_df = pd.DataFrame([request.model_dump()])[FEATURE_COLUMNS]
    prediction = float(model.predict(input_df)[0])

    logger.info(
        "prediction_served",
        extra={
            "extra_fields": {
                "event": "predict",
                "meal": request.meal,
                "hostel": request.hostel,
                "prediction": round(prediction, 4),
            }
        },
    )
    return PredictionResponse(prediction=prediction)
