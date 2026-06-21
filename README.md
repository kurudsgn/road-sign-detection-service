# Road Sign Detection — Inference Service

A reproducible inference service for **traffic-sign detection** on images (and
optionally video). It serves a **single model — the best of five trained
detectors** (YOLOv8n, YOLOv8m, RT-DETR, Faster R-CNN, RetinaNet). Which one is
served is decided entirely by the config, with no code changes.

**Classes (4):** `crosswalk`, `speedlimit`, `stop`, `trafficlight`.

Features:
- FastAPI REST API (`/health`, `/predict`, `/batch_predict`, `/video_predict`, `/stats`, `/metrics`).
- Gradio web UI (annotated image + detections table + latency, plus a stats tab).
- SQLite run history — every inference call is logged and aggregated.
- Supports **both** frameworks via config: Ultralytics (`YOLO`/`RTDETR`) and torchvision (`Faster R-CNN`/`RetinaNet`).
- One-command Docker startup; CPU-only friendly; pytest smoke test.

---

## Project structure

```
cv_project/
├── configs/
│   └── service.yaml          # model type, weights path, threshold, classes
├── data/
│   └── samples/              # sample images for the smoke test / demo
├── models/
│   ├── best.pt               # weights of the best model (the artifact)
│   └── model_card.json       # model metadata (served via /health)
├── src/
│   ├── config.py             # config loading
│   ├── predictor.py          # model loading + inference (both frameworks)
│   ├── schemas.py            # Pydantic schemas
│   ├── db.py                 # SQLite history + statistics
│   └── draw.py               # bounding-box drawing
├── service/
│   ├── api.py                # FastAPI app + endpoints
│   └── ui.py                 # Gradio interface
├── scripts/
│   └── prepare_assets.py     # generate sample images + fetch placeholder weights
├── outputs/
│   ├── annotated/            # saved annotated images/videos
│   └── history.db            # SQLite history (auto-created)
├── tests/
│   └── test_smoke.py         # smoke test
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## The model artifact

The model is shipped as a standalone artifact: weights `models/best.pt` plus
metadata `models/model_card.json` (name, framework, version, training date,
input size, classes, metrics). The service reads the card at startup and returns
it from `/health`.

> **Note on the bundled weights.** This repo ships with a *placeholder* COCO
> `yolov8n` model so the service runs end-to-end out of the box. **Replace it
> with your trained `best.pt`** for real road-sign detection — see
> [Replacing the model](#replacing-the-model).

---

## Quick start with Docker (one command)

```bash
docker compose up --build
```

- API: <http://localhost:8000> (docs at <http://localhost:8000/docs>)
- UI:  <http://localhost:7860>

`outputs/`, `models/` and `configs/` are mounted as volumes, so history,
annotated images, and your model persist outside the container.

---

## Local install & run

Requires Python 3.11+ (3.13 also works locally; Docker pins 3.11).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Generate sample images + fetch the placeholder model (only needed once,
# and only if models/best.pt is missing):
python scripts/prepare_assets.py
```

Run the API:

```bash
uvicorn service.api:app --host 0.0.0.0 --port 8000
```

Run the UI (in a second terminal; talks to the API over HTTP):

```bash
API_URL=http://localhost:8000 python -m service.ui
```

---

## API

| Method | Endpoint          | Description                                              |
|--------|-------------------|---------------------------------------------------------|
| GET    | `/health`         | Liveness + model metadata + `model_loaded`              |
| POST   | `/predict`        | One image → detections, latency, annotated image (b64)  |
| POST   | `/batch_predict`  | Many images → per-image results + summary               |
| POST   | `/video_predict`  | Video → annotated video + summary (`frame_step` query)  |
| GET    | `/stats`          | Aggregated history (counts, avg latency, by-class)      |
| GET    | `/metrics`        | Prometheus-style metrics (bonus)                        |

All responses are JSON. Errors return the proper HTTP code + `{"error": "..."}`.
Every `/predict`, `/batch_predict`, `/video_predict` call is written to history.

### curl examples

```bash
# Health
curl http://localhost:8000/health

# Single image
curl -X POST http://localhost:8000/predict \
  -F "file=@data/samples/sample_stop.jpg"

# Batch
curl -X POST http://localhost:8000/batch_predict \
  -F "files=@data/samples/sample_stop.jpg" \
  -F "files=@data/samples/sample_trafficlight.jpg"

# Video (every 5th frame)
curl -X POST "http://localhost:8000/video_predict?frame_step=5" \
  -F "file=@/path/to/clip.mp4"

# Stats
curl http://localhost:8000/stats
```

`/predict` response shape:

```json
{
  "filename": "sample_stop.jpg",
  "model_version": "1.0",
  "detections": [{"class": "stop", "confidence": 0.94, "bbox": [x1, y1, x2, y2]}],
  "num_detections": 1,
  "latency_ms": 42.1,
  "annotated_image_b64": "<base64 PNG>"
}
```

`bbox` values are absolute pixels `[x1, y1, x2, y2]`. Detections are filtered by
`conf_threshold` from the config.

---

## Tests

```bash
pytest -q
```

The smoke test checks that `/health` reports the model loaded, that `/predict`
returns a valid schema for a sample image, and that a history row is written.
It runs on CPU — no GPU required.

---

## Configuration

Everything is driven by `configs/service.yaml`:

```yaml
model_type: ultralytics        # "ultralytics" or "torchvision"
weights_path: models/best.pt
model_name: yolov8m            # also selects RT-DETR / RetinaNet / Faster R-CNN variants
version: "1.0"
input_size: 640
conf_threshold: 0.25
classes: ["crosswalk", "speedlimit", "stop", "trafficlight"]
db_path: outputs/history.db
annotated_dir: outputs/annotated
```

- Class names come from the config (and `model_card.json`) — not hardcoded.
- All paths are relative to the project root.

---

## Replacing the model

The service supports both frameworks; pick the matching settings.

**Ultralytics (YOLOv8n/m, RT-DETR):**
1. Copy your trained weights to `models/best.pt`.
2. In `configs/service.yaml` set `model_type: ultralytics` and `model_name`
   (e.g. `yolov8m` or `rtdetr` — `rtdetr`/`rt-detr` in the name selects the
   `RTDETR` loader).
3. Update `models/model_card.json`.

**torchvision (Faster R-CNN, RetinaNet):**
1. Save the model's `state_dict` to `models/best.pt`.
2. Set `model_type: torchvision` and `model_name` containing `retina` for
   RetinaNet, otherwise Faster R-CNN is built.
3. Keep `classes` in the right training order — the service rebuilds the
   architecture with `len(classes) + 1` classes (+1 for background) and maps
   `label - 1` back to a class name. Set `input_size` to your training size.

No code changes are needed in either case.

---

## Notes

- `opencv-python-headless` is used for drawing/video so the service runs without
  a display. Docker installs `libgl1`/`libglib2.0-0` for it.
- Bonus items implemented: `/metrics` (Prometheus). Other section-13 ideas
  (ONNX/TorchScript export, CI, Celery queue) are left as optional extensions.
