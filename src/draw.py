"""Drawing bounding boxes on images using OpenCV / PIL."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

# A stable, readable color per class index (BGR for OpenCV).
_PALETTE = [
    (56, 56, 255),    # red-ish
    (56, 255, 56),    # green
    (255, 56, 56),    # blue
    (56, 255, 255),   # yellow
    (255, 56, 255),   # magenta
    (255, 255, 56),   # cyan
]


def _color_for(name: str, classes: list[str]) -> tuple[int, int, int]:
    idx = classes.index(name) if name in classes else abs(hash(name))
    return _PALETTE[idx % len(_PALETTE)]


def draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    classes: list[str],
) -> Image.Image:
    """Return a copy of ``image`` (PIL RGB) with boxes + labels drawn.

    Uses OpenCV for drawing; falls back gracefully if a box is malformed.
    """
    import cv2  # imported lazily so non-drawing code paths don't need it

    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    thickness = max(1, round(0.002 * (h + w)))
    font_scale = max(0.4, 0.0008 * (h + w))

    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        name = det.get("class") or det.get("cls") or "obj"
        conf = float(det.get("confidence", 0.0))
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        color = _color_for(name, classes)

        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness)

        label = f"{name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        ytop = max(0, y1 - th - baseline)
        cv2.rectangle(bgr, (x1, ytop), (x1 + tw, y1), color, -1)
        cv2.putText(
            bgr,
            label,
            (x1, y1 - baseline if y1 - baseline > th else y1 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    out_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb)
