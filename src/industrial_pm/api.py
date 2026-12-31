"""Optional FastAPI service. Import with the api extra installed."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from industrial_pm.features import feature_rows
from industrial_pm.model import ModelBundle

app = FastAPI(title="Industrial PM synthetic demo", version="0.1.0")
MODEL_PATH = Path(os.environ.get("INDUSTRIAL_PM_MODEL", "artifacts/model.joblib"))
FULL_HISTORY = 5  # Prior readings that, with the current one, fill the six-observation window.
_model_lock = Lock()


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> Response:
    """Return 422 even when the rejected input cannot be echoed back as JSON."""
    try:
        return await request_validation_exception_handler(request, exc)
    except ValueError:  # Lone surrogates and NaN/Infinity cannot be encoded.
        errors = [{k: v for k, v in error.items() if k != "input"} for error in exc.errors()]
        content = json.dumps({"detail": jsonable_encoder(errors)})
        return Response(content, status_code=422, media_type="application/json")


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    machine_id: str = Field(min_length=1, max_length=64)
    timestamp: str
    vibration: float = Field(ge=0, le=1000)
    temperature: float = Field(ge=-50, le=500)
    current: float = Field(ge=0, le=10000)
    rpm: float = Field(ge=0, le=100000)

    @field_validator("timestamp")
    @classmethod
    def require_utc_timestamp(cls, value: str) -> str:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError("timestamp must include UTC timezone")
        return value


class PredictionInput(Reading):
    history: list[Reading] = Field(default_factory=list, max_length=FULL_HISTORY)

    @model_validator(mode="after")
    def check_history(self) -> PredictionInput:
        previous = pd.Timestamp(self.timestamp)
        for reading in reversed(self.history):
            if reading.machine_id != self.machine_id:
                raise ValueError("history must belong to the same machine")
            current = pd.Timestamp(reading.timestamp)
            if previous - current != pd.Timedelta(hours=1):
                raise ValueError("history must contain consecutive preceding hourly readings")
            previous = current
        return self


def prediction_features(payload: PredictionInput) -> pd.DataFrame:
    rows = [item.model_dump() for item in payload.history]
    rows.append(payload.model_dump(exclude={"history"}))
    frame = pd.DataFrame(rows)
    frame["timestamp"] = [pd.Timestamp(value) for value in frame["timestamp"]]
    features, _ = feature_rows(frame)
    return features.tail(1).reset_index(drop=True)


@lru_cache(maxsize=1)
def _read_model(path: Path) -> ModelBundle:
    return joblib.load(path)


def load_model(path: Path) -> ModelBundle:
    """Load the model on first use and reuse it; the lock stops concurrent first loads."""
    with _model_lock:
        return _read_model(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": MODEL_PATH.is_file()}


@app.post(
    "/predict",
    response_model=dict,
    responses={503: {"description": "The model artifact is not available."}},
)
def predict(payload: PredictionInput) -> dict | JSONResponse:
    if not MODEL_PATH.is_file():
        return JSONResponse(
            {"status": "unavailable", "reason": "model artifact is not available"}, status_code=503
        )
    timestamp = pd.Timestamp(payload.timestamp)
    bundle = load_model(MODEL_PATH)
    features = prediction_features(payload)
    return {
        "status": "ok",
        "machine_id": payload.machine_id,
        "timestamp": timestamp.isoformat(),
        "failure_next_24h_score": float(bundle.predict_proba(features)[0]),
        "history_complete": len(payload.history) == FULL_HISTORY,
    }
