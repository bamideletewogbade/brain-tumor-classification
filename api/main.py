"""Inference API for the brain tumour MRI classifier (research prototype).

    uvicorn api.main:app --port 8000          # from the repo root
    open http://127.0.0.1:8000/docs           # interactive docs

Endpoints
    GET  /health              liveness + which model is loaded
    GET  /model               the model card: metrics, known limitations, disclaimer
    POST /predict             multipart image upload (field "file")
                              ?explain=true adds a Grad-CAM overlay (base64 PNG)

Configuration (environment variables)
    BTC_MODEL_DIR         exported model directory (default models/custom_cnn_v1)
    BTC_MAX_UPLOAD_MB     upload size limit in MB (default 10)
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.inference.predictor import InputError, Predictor

ROOT = Path(__file__).resolve().parents[1]
Image.MAX_IMAGE_PIXELS = 50_000_000  # PIL raises on anything over 2x this: decompression-bomb guard


def _model_dir() -> Path:
    p = Path(os.environ.get("BTC_MODEL_DIR", "models/custom_cnn_v1"))
    return p if p.is_absolute() else ROOT / p


def _max_upload_bytes() -> int:
    return int(float(os.environ.get("BTC_MAX_UPLOAD_MB", "10")) * 1024 * 1024)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(_model_dir())
    yield


app = FastAPI(
    title="Brain tumour MRI classifier",
    version="0.1.0",
    description="Research and educational prototype. **Not a medical device; not for diagnosis.** "
                "Classifies a single grayscale MRI slice as glioma, meningioma, pituitary tumour or no tumour.",
    lifespan=lifespan,
)


class GradCam(BaseModel):
    explained_class: str
    png_base64: str = Field(description="Grad-CAM heatmap over the image the model saw, PNG, base64")
    note: str


class InputInfo(BaseModel):
    width: int
    height: int
    mode: str


class Prediction(BaseModel):
    model: str
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    tumour_probability: float = Field(description="1 - P(no_tumor)")
    input: InputInfo
    warnings: list[str]
    disclaimer: str
    gradcam: GradCam | None = None


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model": request.app.state.predictor.name}


@app.get("/model")
def model_card(request: Request) -> dict:
    return request.app.state.predictor.card


@app.post("/predict", response_model=Prediction, response_model_exclude_none=True)
async def predict(request: Request, file: UploadFile = File(..., description="MRI slice: JPEG, PNG, BMP or TIFF"),
                  explain: bool = Query(False, description="Include a Grad-CAM overlay")) -> dict:
    limit = _max_upload_bytes()
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {limit // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "Empty upload")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()  # decode now, so a broken file fails here and not inside the model
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(415, f"Not a readable image ({type(e).__name__}). Use JPEG, PNG, BMP or TIFF.")
    try:
        # CPU-bound: run in FastAPI's threadpool so the event loop stays responsive.
        from starlette.concurrency import run_in_threadpool
        return await run_in_threadpool(request.app.state.predictor.predict, img, explain)
    except InputError as e:
        raise HTTPException(422, str(e))
