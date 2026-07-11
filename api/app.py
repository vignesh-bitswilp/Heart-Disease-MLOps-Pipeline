from functools import lru_cache
from pathlib import Path
import logging
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("heart-disease-api")

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

# Prometheus must be attached before app startup
Instrumentator().instrument(app).expose(app, include_in_schema=False)


class PredictionRequest(BaseModel):
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: float
    thal: float


@lru_cache()
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.on_event("startup")
async def startup_event():
    load_model()
    logger.info("Model loaded from %s", MODEL_PATH)
    logger.info("Monitoring enabled at /metrics")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.time()
    response = await call_next(request)
    duration = time.time() - started
    logger.info(
        "%s %s status=%s duration=%.4fs",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        model = load_model()
        input_df = pd.DataFrame([payload.model_dump()])
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(probability >= 0.5)

        return {
            "prediction": prediction,
            "confidence": round(max(probability, 1 - probability), 4),
            "risk_probability": round(probability, 4),
        }
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
