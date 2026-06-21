"""SQLite-backed run history and statistics.

The database is created automatically on first use. All inference calls
(``/predict``, ``/batch_predict``, ``/video_predict``) — successful or failed —
are recorded in the ``runs`` table.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT,
    endpoint        TEXT,
    filename        TEXT,
    model_version   TEXT,
    num_detections  INTEGER,
    avg_confidence  REAL,
    latency_ms      REAL,
    status          TEXT,
    error           TEXT,
    detections_json TEXT
);
"""


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path) -> None:
    """Create the database file and ``runs`` table if they do not exist."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)
        conn.commit()


def log_run(
    db_path: str | Path,
    *,
    endpoint: str,
    filename: str | None,
    model_version: str,
    num_detections: int,
    avg_confidence: float,
    latency_ms: float,
    status: str,
    error: str | None = None,
    detections: list[dict[str, Any]] | None = None,
) -> None:
    """Insert one run record. ``detections`` is stored as JSON for stats."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (timestamp, endpoint, filename, model_version,
                              num_detections, avg_confidence, latency_ms,
                              status, error, detections_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                endpoint,
                filename,
                model_version,
                int(num_detections),
                float(avg_confidence),
                float(latency_ms),
                status,
                error,
                json.dumps(detections or []),
            ),
        )
        conn.commit()


def get_last_runs(db_path: str | Path, n: int = 10) -> list[dict[str, Any]]:
    """Return the ``n`` most recent runs (newest first)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, filename, num_detections, latency_ms, status
            FROM runs ORDER BY id DESC LIMIT ?
            """,
            (n,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_stats(db_path: str | Path, last_n: int = 10) -> dict[str, Any]:
    """Aggregate statistics across all recorded runs."""
    init_db(db_path)
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        successful = conn.execute(
            "SELECT COUNT(*) FROM runs WHERE status = 'ok'"
        ).fetchone()[0]
        errors = conn.execute(
            "SELECT COUNT(*) FROM runs WHERE status != 'ok'"
        ).fetchone()[0]
        avg_latency = conn.execute(
            "SELECT AVG(latency_ms) FROM runs"
        ).fetchone()[0]
        # Average confidence only over successful runs that found something.
        avg_conf = conn.execute(
            "SELECT AVG(avg_confidence) FROM runs "
            "WHERE status = 'ok' AND num_detections > 0"
        ).fetchone()[0]
        det_rows = conn.execute(
            "SELECT detections_json FROM runs WHERE status = 'ok'"
        ).fetchall()

    detections_by_class: dict[str, int] = {}
    for row in det_rows:
        try:
            dets = json.loads(row["detections_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            continue
        for d in dets:
            name = d.get("class") or d.get("cls")
            if name is None:
                continue
            detections_by_class[name] = detections_by_class.get(name, 0) + 1

    return {
        "total_requests": int(total),
        "successful": int(successful),
        "errors": int(errors),
        "avg_latency_ms": round(float(avg_latency), 2) if avg_latency else 0.0,
        "avg_confidence": round(float(avg_conf), 4) if avg_conf else 0.0,
        "detections_by_class": detections_by_class,
        "last_runs": get_last_runs(db_path, last_n),
    }
