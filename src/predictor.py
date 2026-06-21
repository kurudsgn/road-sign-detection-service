"""Model loading and inference for both supported frameworks.

The ``Predictor`` reads the service config and, depending on ``model_type``,
loads either an Ultralytics model (YOLOv8n/m, RT-DETR) or a torchvision detector
(Faster R-CNN, RetinaNet). The public ``predict(image)`` method returns a single
unified format for both cases:

    [{"class": str, "confidence": float, "bbox": [x1, y1, x2, y2]}, ...]

with ``bbox`` in absolute pixels of the *original* image.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from .config import ServiceConfig


class Predictor:
    def __init__(self, config: ServiceConfig | None = None):
        self.cfg = config or ServiceConfig.load()
        self.classes = self.cfg.classes
        self.model_type = self.cfg.model_type
        self._model = None
        self._backend = None  # "ultralytics" | "torchvision"
        self._load()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        weights = str(self.cfg.weights_path)
        if not self.cfg.weights_path.exists():
            raise FileNotFoundError(
                f"Weights not found: {weights}. "
                "Place the trained model at this path (see configs/service.yaml)."
            )

        if self.model_type == "ultralytics":
            self._load_ultralytics(weights)
        elif self.model_type == "torchvision":
            self._load_torchvision(weights)
        else:
            raise ValueError(
                f"Unknown model_type '{self.model_type}'. "
                "Use 'ultralytics' or 'torchvision'."
            )

    def _load_ultralytics(self, weights: str) -> None:
        # RT-DETR weights also load fine through the YOLO wrapper, but we honor
        # an explicit model_name hint for clarity.
        if "rtdetr" in self.cfg.model_name.lower() or "rt-detr" in self.cfg.model_name.lower():
            from ultralytics import RTDETR as _Model
        else:
            from ultralytics import YOLO as _Model
        self._model = _Model(weights)
        self._backend = "ultralytics"

    def _load_torchvision(self, weights: str) -> None:
        import torch

        num_classes = len(self.classes) + 1  # +1 for background
        model = self._build_torchvision_arch(num_classes)
        state = torch.load(weights, map_location="cpu")
        # Accept either a raw state_dict or a checkpoint dict containing one.
        if isinstance(state, dict) and "model" in state and not _looks_like_state_dict(state):
            state = state["model"]
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()
        self._model = model
        self._backend = "torchvision"

    def _build_torchvision_arch(self, num_classes: int):
        """Rebuild the detector architecture with the right number of classes.

        Chooses Faster R-CNN vs RetinaNet from ``model_name``.
        """
        import torchvision
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        name = self.cfg.model_name.lower()
        size = self.cfg.input_size

        if "retina" in name:
            from functools import partial

            import torch
            from torchvision.models.detection.retinanet import RetinaNetHead

            model = torchvision.models.detection.retinanet_resnet50_fpn(
                weights=None, num_classes=num_classes,
                min_size=size, max_size=size,
            )
            return model

        # Default: Faster R-CNN ResNet50 FPN.
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None, num_classes=num_classes,
            min_size=size, max_size=size,
        )
        return model

    @property
    def backend(self) -> str:
        return self._backend or self.model_type

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict(self, image: Image.Image) -> list[dict[str, Any]]:
        """Run inference on a PIL image, return unified detection dicts."""
        if self._backend == "ultralytics":
            return self._predict_ultralytics(image)
        return self._predict_torchvision(image)

    def predict_timed(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
        """Like ``predict`` but also returns latency in milliseconds."""
        t0 = time.perf_counter()
        dets = self.predict(image)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return dets, latency_ms

    def _class_name(self, idx: int, model_names: dict | None = None) -> str:
        """Map a class index to a name.

        Prefer the config class list (canonical order from training). If the
        loaded model has a different number of classes (e.g. a placeholder
        pretrained model), fall back to the model's own names so nothing crashes.
        """
        if 0 <= idx < len(self.classes):
            if model_names is None or len(model_names) == len(self.classes):
                return self.classes[idx]
        if model_names is not None and idx in model_names:
            return str(model_names[idx])
        return str(idx)

    def _predict_ultralytics(self, image: Image.Image) -> list[dict[str, Any]]:
        res = self._model.predict(
            image,
            imgsz=self.cfg.input_size,
            conf=self.cfg.conf_threshold,
            verbose=False,
        )[0]
        names = getattr(self._model, "names", None) or getattr(res, "names", None)

        out: list[dict[str, Any]] = []
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
            out.append({
                "class": self._class_name(int(cls), names),
                "confidence": round(float(conf), 4),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
            })
        return out

    def _predict_torchvision(self, image: Image.Image) -> list[dict[str, Any]]:
        import torch
        from torchvision.transforms.functional import to_tensor

        rgb = image.convert("RGB")
        tensor = to_tensor(rgb)  # [0, 1], CxHxW; model handles resize internally
        with torch.no_grad():
            pred = self._model([tensor])[0]

        boxes = pred["boxes"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()
        labels = pred["labels"].cpu().numpy().astype(int)

        out: list[dict[str, Any]] = []
        for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
            if score < self.cfg.conf_threshold:
                continue
            # torchvision labels are shifted by +1 (0 = background).
            out.append({
                "class": self._class_name(int(label) - 1),
                "confidence": round(float(score), 4),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
            })
        return out


def _looks_like_state_dict(d: dict) -> bool:
    """Heuristic: a state_dict maps parameter names (str) to tensors."""
    if not d:
        return False
    keys = list(d.keys())
    return all(isinstance(k, str) for k in keys) and any(
        "." in k for k in keys
    )
