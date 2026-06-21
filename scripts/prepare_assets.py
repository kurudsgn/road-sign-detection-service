"""Prepare local assets so the service is runnable out of the box.

1. Generates a few synthetic sample images in ``data/samples/`` (if empty) so
   the smoke test and UI have something to chew on.
2. If ``models/best.pt`` is missing, downloads a small pretrained Ultralytics
   model (yolov8n) to use as a PLACEHOLDER. Replace it with your real trained
   ``best.pt`` for meaningful road-sign detections (see README).

Usage:
    python scripts/prepare_assets.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
MODELS = ROOT / "models"


def make_samples() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    existing = list(SAMPLES.glob("*.jpg")) + list(SAMPLES.glob("*.png"))
    if existing:
        print(f"[samples] {len(existing)} already present, skipping.")
        return

    def base(color):
        img = Image.new("RGB", (640, 480), (235, 235, 235))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 360, 640, 480], fill=(120, 120, 120))  # road
        return img, d

    # 1: red octagon (stop-like)
    img, d = base(None)
    d.polygon([(250, 120), (390, 120), (480, 210), (480, 350),
               (390, 440), (250, 440), (160, 350), (160, 210)],
              fill=(200, 30, 30), outline=(255, 255, 255))
    d.text((300, 270), "STOP", fill=(255, 255, 255))
    img.save(SAMPLES / "sample_stop.jpg", quality=90)

    # 2: red circle (speedlimit-like)
    img, d = base(None)
    d.ellipse([220, 120, 420, 320], outline=(200, 30, 30), width=18,
              fill=(255, 255, 255))
    d.text((300, 200), "50", fill=(20, 20, 20))
    img.save(SAMPLES / "sample_speedlimit.jpg", quality=90)

    # 3: blue square (crosswalk-like)
    img, d = base(None)
    d.rectangle([240, 120, 420, 300], fill=(30, 60, 200))
    for x in range(260, 410, 25):
        d.rectangle([x, 150, x + 12, 280], fill=(255, 255, 255))
    img.save(SAMPLES / "sample_crosswalk.jpg", quality=90)

    # 4: traffic light
    img, d = base(None)
    d.rectangle([290, 110, 360, 300], fill=(30, 30, 30))
    d.ellipse([300, 120, 350, 170], fill=(220, 40, 40))
    d.ellipse([300, 180, 350, 230], fill=(220, 200, 40))
    d.ellipse([300, 240, 350, 290], fill=(40, 200, 60))
    img.save(SAMPLES / "sample_trafficlight.jpg", quality=90)

    print(f"[samples] generated 4 synthetic images in {SAMPLES}")


def ensure_model() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / "best.pt"
    if target.exists():
        print(f"[model] {target} already present, skipping.")
        return
    print("[model] models/best.pt missing — fetching placeholder yolov8n.pt ...")
    try:
        from ultralytics import YOLO

        # Triggers download of yolov8n.pt into the ultralytics cache.
        m = YOLO("yolov8n.pt")
        src = Path(m.ckpt_path) if getattr(m, "ckpt_path", None) else None
        if src and src.exists():
            shutil.copy(src, target)
        else:
            # Fallback: locate the downloaded file.
            for cand in [Path.cwd() / "yolov8n.pt"]:
                if cand.exists():
                    shutil.copy(cand, target)
                    break
        if target.exists():
            print(f"[model] placeholder weights written to {target}")
            print("[model] NOTE: this is a generic COCO model. Replace with "
                  "your trained best.pt for real road-sign detection.")
        else:
            print("[model] WARNING: could not place weights automatically.")
    except Exception as exc:  # noqa: BLE001
        print(f"[model] WARNING: could not fetch placeholder model: {exc}")


if __name__ == "__main__":
    make_samples()
    ensure_model()
