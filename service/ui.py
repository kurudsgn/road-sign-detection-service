"""Gradio web interface.

Talks to the FastAPI service over HTTP (configurable via ``API_URL``). Two tabs:
  * Detection — upload an image, see annotated result + detections table + latency.
  * Statistics — aggregated history from /stats.

Run standalone:  python -m service.ui   (serves on :7860)
"""
from __future__ import annotations

import base64
import glob
import io
import os
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _sample_images() -> list[str]:
    """Sample images shipped with the project, shown as clickable examples."""
    files: list[str] = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        files.extend(sorted(glob.glob(str(SAMPLES_DIR / ext))))
    return files


def _detect(image: Image.Image):
    if image is None:
        return None, [], "No image provided."
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": ("upload.png", buf, "image/png")},
            timeout=120,
        )
    except requests.RequestException as exc:
        return None, [], f"Request failed: {exc}"

    if resp.status_code != 200:
        try:
            msg = resp.json().get("error", resp.text)
        except Exception:
            msg = resp.text
        return None, [], f"Error {resp.status_code}: {msg}"

    data = resp.json()
    annotated = None
    if data.get("annotated_image_b64"):
        annotated = Image.open(
            io.BytesIO(base64.b64decode(data["annotated_image_b64"]))
        )
    rows = [
        [d["class"], round(float(d["confidence"]), 3),
         [round(v, 1) for v in d["bbox"]]]
        for d in data.get("detections", [])
    ]
    info = (
        f"**{data.get('num_detections', 0)}** detections · "
        f"latency **{data.get('latency_ms', 0)} ms** · "
        f"model v{data.get('model_version', '?')}"
    )
    return annotated, rows, info


def _stats():
    try:
        resp = requests.get(f"{API_URL}/stats", timeout=30)
        resp.raise_for_status()
        s = resp.json()
    except requests.RequestException as exc:
        return f"Could not load stats: {exc}", [], []

    summary = (
        f"**Total requests:** {s['total_requests']}  ·  "
        f"**OK:** {s['successful']}  ·  **Errors:** {s['errors']}  ·  "
        f"**Avg latency:** {s['avg_latency_ms']} ms  ·  "
        f"**Avg confidence:** {s['avg_confidence']}"
    )
    by_class = [[k, v] for k, v in s.get("detections_by_class", {}).items()]
    last = [
        [r.get("timestamp", ""), r.get("filename", ""),
         r.get("num_detections", 0), r.get("latency_ms", 0), r.get("status", "")]
        for r in s.get("last_runs", [])
    ]
    return summary, by_class, last


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Road Sign Detection") as demo:
        gr.Markdown("# 🚦 Road Sign Detection Service")
        with gr.Tab("Detection"):
            with gr.Row():
                inp = gr.Image(type="pil", label="Input image")
                out = gr.Image(type="pil", label="Annotated")
            btn = gr.Button("Detect", variant="primary")
            info = gr.Markdown()
            table = gr.Dataframe(
                headers=["class", "confidence", "bbox [x1,y1,x2,y2]"],
                label="Detections",
            )
            btn.click(_detect, inputs=inp, outputs=[out, table, info])

            samples = _sample_images()
            if samples:
                gr.Examples(
                    examples=[[f] for f in samples],
                    inputs=inp,
                    outputs=[out, table, info],
                    fn=_detect,
                    run_on_click=True,
                    label="Примеры из датасета (клик — загрузить и распознать)",
                    examples_per_page=12,
                )

        with gr.Tab("Statistics"):
            refresh = gr.Button("Refresh stats")
            summary = gr.Markdown()
            by_class = gr.Dataframe(headers=["class", "count"],
                                    label="Detections by class")
            last_runs = gr.Dataframe(
                headers=["timestamp", "filename", "num_detections",
                         "latency_ms", "status"],
                label="Last runs",
            )
            refresh.click(_stats, outputs=[summary, by_class, last_runs])
            demo.load(_stats, outputs=[summary, by_class, last_runs])

    return demo


def main() -> None:
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("UI_PORT", 7860)))


if __name__ == "__main__":
    main()
