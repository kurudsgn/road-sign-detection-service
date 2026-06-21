"""Smoke test: the service starts, answers, and writes history.

Runs on CPU, no GPU required. Uses an image from data/samples/.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from service.api import CONFIG, app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _first_sample() -> Path:
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files = sorted(SAMPLES_DIR.glob(ext))
        if files:
            return files[0]
    pytest.skip("No sample images found in data/samples/")


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is True, f"Model not loaded: {body.get('error')}"
    assert body["framework"] in ("ultralytics", "torchvision")
    assert isinstance(body["classes"], list) and body["classes"]


def test_predict_and_history(client: TestClient):
    sample = _first_sample()

    # count existing rows
    db_path = CONFIG.db_path
    before = _row_count(db_path)

    with open(sample, "rb") as f:
        resp = client.post(
            "/predict",
            files={"file": (sample.name, f, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert isinstance(body["detections"], list)
    assert isinstance(body["latency_ms"], (int, float))
    assert body["num_detections"] == len(body["detections"])
    assert body["model_version"] == CONFIG.version
    assert body["annotated_image_b64"]  # non-empty base64

    # history was written
    after = _row_count(db_path)
    assert after == before + 1


def test_stats(client: TestClient):
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    for key in ("total_requests", "successful", "errors", "avg_latency_ms",
                "detections_by_class", "last_runs"):
        assert key in body
    assert body["total_requests"] >= 1


def _row_count(db_path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    finally:
        conn.close()
