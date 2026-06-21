"""Pydantic schemas for request/response payloads."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """A single detected object."""
    cls: str = Field(..., alias="class", description="Class name")
    confidence: float = Field(..., description="Detection confidence in [0, 1]")
    bbox: list[float] = Field(..., description="Absolute pixels [x1, y1, x2, y2]")

    model_config = {"populate_by_name": True}


class PredictResponse(BaseModel):
    filename: str
    model_version: str
    detections: list[Detection]
    num_detections: int
    latency_ms: float
    annotated_image_b64: str | None = None


class BatchItem(BaseModel):
    filename: str
    num_detections: int
    latency_ms: float
    detections: list[Detection]


class BatchSummary(BaseModel):
    images: int
    total_detections: int
    avg_latency_ms: float


class BatchPredictResponse(BaseModel):
    results: list[BatchItem]
    summary: BatchSummary


class VideoPredictResponse(BaseModel):
    frames_processed: int
    total_detections: int
    avg_latency_ms: float
    annotated_video: str


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str
    framework: str
    classes: list[str]
    model_loaded: bool


class LastRun(BaseModel):
    timestamp: str
    filename: str | None = None
    num_detections: int
    latency_ms: float
    status: str


class StatsResponse(BaseModel):
    total_requests: int
    successful: int
    errors: int
    avg_latency_ms: float
    avg_confidence: float
    detections_by_class: dict[str, int]
    last_runs: list[LastRun]


class ErrorResponse(BaseModel):
    error: str
