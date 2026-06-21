"""FastAPI application exposing the inference endpoints.

Endpoints: /health, /predict, /batch_predict, /video_predict, /stats.
Every inference call is recorded in the SQLite history (see src/db.py).
"""
from __future__ import annotations

import base64
import io
import json
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from src import db
from src.config import PROJECT_ROOT, ServiceConfig
from src.draw import draw_detections
from src.predictor import Predictor

# --------------------------------------------------------------------------- #
# App state (loaded once at import / startup)
# --------------------------------------------------------------------------- #
CONFIG = ServiceConfig.load()
MODEL_CARD_PATH = PROJECT_ROOT / "models" / "model_card.json"


def _load_model_card() -> dict[str, Any]:
    if MODEL_CARD_PATH.exists():
        with open(MODEL_CARD_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


MODEL_CARD = _load_model_card()

# The predictor is created lazily so the app can still answer /health (with
# model_loaded=false) and report a clear error if weights are missing.
_predictor: Predictor | None = None
_load_error: str | None = None


def get_predictor() -> Predictor:
    global _predictor, _load_error
    if _predictor is None:
        _predictor = Predictor(CONFIG)
        _load_error = None
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _load_error
    db.init_db(CONFIG.db_path)
    CONFIG.annotated_dir.mkdir(parents=True, exist_ok=True)
    try:
        get_predictor()
    except Exception as exc:  # pragma: no cover - exercised when weights absent
        _load_error = str(exc)
    yield


app = FastAPI(
    title="Road Sign Detection Service",
    version=CONFIG.version,
    description="Inference service for traffic-sign detection (4 classes).",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _avg_conf(detections: list[dict[str, Any]]) -> float:
    if not detections:
        return 0.0
    return float(np.mean([d["confidence"] for d in detections]))


def _read_image(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _to_b64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _save_annotated(image: Image.Image, filename: str) -> Path:
    CONFIG.annotated_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename or "image").stem
    out_path = CONFIG.annotated_dir / f"{stem}_{int(time.time()*1000)}.png"
    image.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict[str, Any]:
    loaded = False
    try:
        loaded = get_predictor().loaded
    except Exception as exc:
        global _load_error
        _load_error = str(exc)
    resp: dict[str, Any] = {
        "status": "ok" if loaded else "degraded",
        "model": CONFIG.model_name,
        "version": CONFIG.version,
        "framework": CONFIG.model_type,
        "classes": CONFIG.classes,
        "model_loaded": loaded,
        "model_card": MODEL_CARD,
    }
    if not loaded and _load_error:
        resp["error"] = _load_error
    return resp


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    filename = file.filename or "uploaded"
    try:
        raw = await file.read()
        image = _read_image(raw)
        predictor = get_predictor()
        detections, latency_ms = predictor.predict_timed(image)

        annotated = draw_detections(image, detections, CONFIG.classes)
        _save_annotated(annotated, filename)

        result = {
            "filename": filename,
            "model_version": CONFIG.version,
            "detections": detections,
            "num_detections": len(detections),
            "latency_ms": round(latency_ms, 2),
            "annotated_image_b64": _to_b64_png(annotated),
        }
        db.log_run(
            CONFIG.db_path, endpoint="predict", filename=filename,
            model_version=CONFIG.version, num_detections=len(detections),
            avg_confidence=_avg_conf(detections), latency_ms=latency_ms,
            status="ok", detections=detections,
        )
        return JSONResponse(result)
    except (UnidentifiedImageError, ValueError) as exc:
        return _error_response("predict", filename, exc, 400)
    except Exception as exc:  # noqa: BLE001
        return _error_response("predict", filename, exc, 500)


@app.post("/batch_predict")
async def batch_predict(files: list[UploadFile] = File(...)) -> JSONResponse:
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_dets = 0
    try:
        predictor = get_predictor()
    except Exception as exc:  # noqa: BLE001
        return _error_response("batch_predict", None, exc, 500)

    for file in files:
        filename = file.filename or "uploaded"
        try:
            raw = await file.read()
            image = _read_image(raw)
            detections, latency_ms = predictor.predict_timed(image)
            annotated = draw_detections(image, detections, CONFIG.classes)
            _save_annotated(annotated, filename)

            results.append({
                "filename": filename,
                "num_detections": len(detections),
                "latency_ms": round(latency_ms, 2),
                "detections": detections,
            })
            latencies.append(latency_ms)
            total_dets += len(detections)
            db.log_run(
                CONFIG.db_path, endpoint="batch_predict", filename=filename,
                model_version=CONFIG.version, num_detections=len(detections),
                avg_confidence=_avg_conf(detections), latency_ms=latency_ms,
                status="ok", detections=detections,
            )
        except Exception as exc:  # noqa: BLE001
            results.append({
                "filename": filename, "num_detections": 0,
                "latency_ms": 0.0, "detections": [], "error": str(exc),
            })
            db.log_run(
                CONFIG.db_path, endpoint="batch_predict", filename=filename,
                model_version=CONFIG.version, num_detections=0,
                avg_confidence=0.0, latency_ms=0.0, status="error",
                error=str(exc),
            )

    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    return JSONResponse({
        "results": results,
        "summary": {
            "images": len(files),
            "total_detections": total_dets,
            "avg_latency_ms": round(avg_latency, 2),
        },
    })


@app.post("/video_predict")
async def video_predict(
    file: UploadFile = File(...), frame_step: int = 5
) -> JSONResponse:
    import cv2

    filename = file.filename or "video.mp4"
    tmp_in = None
    try:
        predictor = get_predictor()
        raw = await file.read()
        suffix = Path(filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(raw)
            tmp_in = tf.name

        cap = cv2.VideoCapture(tmp_in)
        if not cap.isOpened():
            raise ValueError("Could not open video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        CONFIG.annotated_dir.mkdir(parents=True, exist_ok=True)
        out_path = CONFIG.annotated_dir / f"{Path(filename).stem}_out.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps / max(1, frame_step),
                                 (width, height))

        frames_processed = 0
        total_dets = 0
        latencies: list[float] = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, frame_step) == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                detections, latency_ms = predictor.predict_timed(pil)
                annotated = draw_detections(pil, detections, CONFIG.classes)
                bgr = cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR)
                writer.write(bgr)
                frames_processed += 1
                total_dets += len(detections)
                latencies.append(latency_ms)
            frame_idx += 1

        cap.release()
        writer.release()

        avg_latency = float(np.mean(latencies)) if latencies else 0.0
        db.log_run(
            CONFIG.db_path, endpoint="video_predict", filename=filename,
            model_version=CONFIG.version, num_detections=total_dets,
            avg_confidence=0.0, latency_ms=avg_latency, status="ok",
        )
        return JSONResponse({
            "frames_processed": frames_processed,
            "total_detections": total_dets,
            "avg_latency_ms": round(avg_latency, 2),
            "annotated_video": str(out_path.relative_to(PROJECT_ROOT))
            if out_path.is_relative_to(PROJECT_ROOT) else str(out_path),
        })
    except Exception as exc:  # noqa: BLE001
        return _error_response("video_predict", filename, exc, 500)
    finally:
        if tmp_in and Path(tmp_in).exists():
            Path(tmp_in).unlink(missing_ok=True)


@app.get("/stats")
def stats() -> dict[str, Any]:
    return db.get_stats(CONFIG.db_path)


@app.get("/metrics")
def metrics() -> Any:
    """Minimal Prometheus-style metrics (bonus, section 13)."""
    from fastapi.responses import PlainTextResponse

    s = db.get_stats(CONFIG.db_path)
    lines = [
        "# HELP inference_requests_total Total inference requests.",
        "# TYPE inference_requests_total counter",
        f"inference_requests_total {s['total_requests']}",
        "# HELP inference_requests_successful Successful inference requests.",
        "# TYPE inference_requests_successful counter",
        f"inference_requests_successful {s['successful']}",
        "# HELP inference_requests_errors Failed inference requests.",
        "# TYPE inference_requests_errors counter",
        f"inference_requests_errors {s['errors']}",
        "# HELP inference_latency_ms_avg Average inference latency (ms).",
        "# TYPE inference_latency_ms_avg gauge",
        f"inference_latency_ms_avg {s['avg_latency_ms']}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n")


def _error_response(endpoint: str, filename: str | None, exc: Exception,
                    code: int) -> JSONResponse:
    db.log_run(
        CONFIG.db_path, endpoint=endpoint, filename=filename,
        model_version=CONFIG.version, num_detections=0, avg_confidence=0.0,
        latency_ms=0.0, status="error", error=str(exc),
    )
    return JSONResponse({"error": str(exc)}, status_code=code)
