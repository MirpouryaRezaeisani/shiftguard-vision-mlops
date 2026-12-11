import os
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List
from app.inference_engine import ShiftGuardEngine

class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    predictive_entropy: float
    conformal_target_coverage_pct: float
    conformal_set_size: int
    conformal_prediction_set: List[dict]
    requires_human_review: bool
    inference_latency_ms: float

engine: ShiftGuardEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    model_path = os.getenv("ONNX_MODEL_PATH", "checkpoints/convnext_calibrated_int8.onnx")
    meta_path = os.getenv("PROD_META_PATH", "checkpoints/production_metadata.json")
    engine = ShiftGuardEngine(model_path=model_path, meta_path=meta_path)
    yield

app = FastAPI(
    title="ShiftGuard Vision MLOps API",
    description="Calibrated ONNX INT8 Vision Classifier with Conformal Prediction Abstention Guardrails",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": engine is not None}

@app.get("/model-info")
def model_info():
    if engine is None:
        raise HTTPException(status_code=503, detail="Model engine not initialized")
    return {"model_path": engine.model_path, "metadata": engine.meta}

@app.get("/metrics")
def service_metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="Model engine not initialized")
    lats = np.array(engine.latencies_ms) if engine.latencies_ms else np.array([0.0])
    abs_rate = round(engine.total_abstentions / max(engine.total_requests, 1) * 100.0, 2)
    return {
        "total_requests": engine.total_requests,
        "total_human_referrals": engine.total_abstentions,
        "human_referral_rate_pct": abs_rate,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    if engine is None:
        raise HTTPException(status_code=503, detail="Model engine not initialized")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")
    raw_bytes = await file.read()
    try:
        return engine.predict(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to process image: {str(exc)}")
