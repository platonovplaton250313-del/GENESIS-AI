"""Append-only hash-chained experiment ledger backed by SQLite."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ZERO_HASH = "0" * 64
HASH_FIELDS = ("dataset_sha256", "benchmark_sha256", "config_sha256")


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class ExperimentLedger:
    """Records experiment metadata and detects edits/reordering in the event chain."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS experiments ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT NOT NULL, "
                    "payload_json TEXT NOT NULL, previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE)"
                )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0)
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    @staticmethod
    def _validate_hash(value: Any, label: str, *, optional: bool = False) -> None:
        if optional and value is None:
            return
        if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")

    def append(
        self,
        *,
        experiment_id: str,
        stage: str,
        dataset_sha256: str,
        benchmark_sha256: str,
        config_sha256: str,
        checkpoint_sha256: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        for label, value in (("experiment_id", experiment_id), ("stage", stage)):
            if not isinstance(value, str) or not value.strip() or len(value) > 160:
                raise ValueError(f"{label} must be non-empty text of at most 160 characters")
        for field in HASH_FIELDS:
            self._validate_hash(locals()[field], field)
        self._validate_hash(checkpoint_sha256, "checkpoint_sha256", optional=True)
        if metrics is not None and not isinstance(metrics, dict):
            raise TypeError("metrics must be a dictionary")

        payload = {
            "experiment_id": experiment_id.strip(),
            "stage": stage.strip(),
            "dataset_sha256": dataset_sha256,
            "benchmark_sha256": benchmark_sha256,
            "config_sha256": config_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "metrics": metrics or {},
        }
        payload_json = _canonical(payload)
        created = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT event_hash FROM experiments ORDER BY id DESC LIMIT 1").fetchone()
            previous_hash = row[0] if row else ZERO_HASH
            event_hash = hashlib.sha256((previous_hash + "\n" + created + "\n" + payload_json).encode("utf-8")).hexdigest()
            db.execute(
                "INSERT INTO experiments(created_utc,payload_json,previous_hash,event_hash) VALUES(?,?,?,?)",
                (created, payload_json, previous_hash, event_hash),
            )
            db.commit()
        return {"created_utc": created, **payload, "previous_hash": previous_hash, "event_hash": event_hash}

    def verify(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id,created_utc,payload_json,previous_hash,event_hash FROM experiments ORDER BY id ASC"
            ).fetchall()
        previous_hash = ZERO_HASH
        for row_id, created, payload_json, stored_previous, stored_hash in rows:
            try:
                payload = json.loads(payload_json)
                expected = hashlib.sha256((previous_hash + "\n" + created + "\n" + _canonical(payload)).encode("utf-8")).hexdigest()
            except (TypeError, ValueError, json.JSONDecodeError):
                return {"status": "tampered", "valid": False, "events": len(rows), "invalid_event_id": row_id}
            if stored_previous != previous_hash or stored_hash != expected:
                return {"status": "tampered", "valid": False, "events": len(rows), "invalid_event_id": row_id}
            previous_hash = stored_hash
        return {"status": "valid", "valid": True, "events": len(rows), "head_hash": previous_hash}

    def history(self, limit: int = 100) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= 10_000:
            raise ValueError("limit must be an integer between 1 and 10000")
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT created_utc,payload_json,previous_hash,event_hash FROM experiments ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"created_utc": row[0], **json.loads(row[1]), "previous_hash": row[2], "event_hash": row[3]}
            for row in rows
        ]
