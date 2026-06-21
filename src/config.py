"""Configuration loading for the inference service.

Reads ``configs/service.yaml`` and exposes it as a typed object. All paths in
the config are interpreted relative to the project root so the service works
regardless of the current working directory.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Project root = parent of the ``src`` package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "service.yaml"


def _abs(path: str | os.PathLike[str]) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass
class ServiceConfig:
    model_type: str
    weights_path: Path
    model_name: str
    version: str
    input_size: int
    conf_threshold: float
    classes: list[str]
    db_path: Path
    annotated_dir: Path
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> "ServiceConfig":
        cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        return cls(
            model_type=str(data["model_type"]).lower(),
            weights_path=_abs(data["weights_path"]),
            model_name=str(data.get("model_name", "model")),
            version=str(data.get("version", "1.0")),
            input_size=int(data.get("input_size", 640)),
            conf_threshold=float(data.get("conf_threshold", 0.25)),
            classes=list(data["classes"]),
            db_path=_abs(data.get("db_path", "outputs/history.db")),
            annotated_dir=_abs(data.get("annotated_dir", "outputs/annotated")),
            raw=data,
        )
