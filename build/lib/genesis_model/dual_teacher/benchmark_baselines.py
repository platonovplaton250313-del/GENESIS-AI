"""Immutable benchmark baseline registry and apples-to-apples comparison."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _metrics(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("metrics must be an object")
    overall = value.get("pass_rate")
    if type(overall) not in (int, float) or not 0.0 <= float(overall) <= 1.0:
        raise ValueError("metrics.pass_rate must be between 0 and 1")
    categories = value.get("category_metrics", {})
    if not isinstance(categories, dict):
        raise ValueError("metrics.category_metrics must be an object")
    normalized: dict[str, dict[str, float]] = {}
    for name, item in categories.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(item, dict):
            raise ValueError("category metrics have invalid structure")
        rate = item.get("pass_rate")
        if type(rate) not in (int, float) or not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"category pass_rate is invalid: {name}")
        normalized[name] = {"pass_rate": float(rate)}
    return {"pass_rate": float(overall), "category_metrics": normalized}


class BenchmarkBaselineRegistry:
    """Stores immutable baseline records; comparisons require equivalent suites."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS baselines ("
                    "baseline_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, "
                    "record_json TEXT NOT NULL, record_sha256 TEXT NOT NULL)"
                )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0)
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    def register(
        self,
        *,
        baseline_id: str,
        suite_id: str,
        suite_sha256: str,
        case_count: int,
        model_id: str,
        checkpoint_sha256: str,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        for name, value in (("baseline_id", baseline_id), ("suite_id", suite_id), ("model_id", model_id)):
            if not isinstance(value, str) or not value.strip() or len(value) > 160:
                raise ValueError(f"{name} must be non-empty text of at most 160 characters")
        if not _valid_hash(suite_sha256):
            raise ValueError("suite_sha256 must be a lowercase SHA-256 digest")
        if not _valid_hash(checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest")
        if type(case_count) is not int or case_count <= 0:
            raise ValueError("case_count must be a positive integer")
        normalized_metrics = _metrics(metrics)
        category_values = list(metrics.get("category_metrics", {}).values())
        if category_values:
            counts = [item.get("case_count") for item in category_values if isinstance(item, dict)]
            if len(counts) != len(category_values) or any(type(count) is not int or count < 0 for count in counts):
                raise ValueError("category case_count values are invalid")
            if sum(counts) != case_count:
                raise ValueError("category case_count does not reconcile with suite size")

        record = {
            "schema_version": 1,
            "baseline_id": baseline_id.strip(),
            "suite_id": suite_id.strip(),
            "suite_sha256": suite_sha256,
            "case_count": case_count,
            "model_id": model_id.strip(),
            "checkpoint_sha256": checkpoint_sha256,
            "metrics": normalized_metrics,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        rendered = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "INSERT INTO baselines(baseline_id,created_utc,record_json,record_sha256) VALUES(?,?,?,?)",
                    (record["baseline_id"], record["created_utc"], rendered, digest),
                )
        return {**record, "record_sha256": digest}

    def compare(
        self,
        baseline_id: str,
        *,
        suite_sha256: str,
        case_count: int,
        model_id: str,
        checkpoint_sha256: str,
        metrics: dict[str, Any],
        epsilon: float = 1e-12,
    ) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT record_json,record_sha256 FROM baselines WHERE baseline_id = ?",
                (baseline_id,),
            ).fetchone()
        if row is None:
            return {"status": "blocked", "comparable": False, "reason": "baseline not found"}
        rendered, stored_digest = row
        actual_digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        if actual_digest != stored_digest:
            return {"status": "baseline_tampered", "comparable": False, "reason": "baseline record hash mismatch"}
        baseline = json.loads(rendered)
        if not _valid_hash(suite_sha256) or not _valid_hash(checkpoint_sha256):
            raise ValueError("candidate suite and checkpoint hashes must be valid SHA-256 digests")
        if type(case_count) is not int or case_count <= 0:
            raise ValueError("case_count must be a positive integer")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be non-empty text")
        if type(epsilon) not in (int, float) or epsilon < 0:
            raise ValueError("epsilon must be non-negative")

        candidate_metrics = _metrics(metrics)
        category_values = list(metrics.get("category_metrics", {}).values())
        if category_values:
            counts = [item.get("case_count") for item in category_values if isinstance(item, dict)]
            if len(counts) != len(category_values) or any(type(count) is not int or count < 0 for count in counts):
                raise ValueError("category case_count values are invalid")
            if sum(counts) != case_count:
                raise ValueError("category case_count does not reconcile with suite size")
        reasons = []
        if suite_sha256 != baseline["suite_sha256"] or case_count != baseline["case_count"]:
            reasons.append("evaluation suite identity differs from baseline")
        if model_id != baseline["model_id"]:
            reasons.append("model identity differs from baseline")
        if set(candidate_metrics["category_metrics"]) != set(baseline["metrics"]["category_metrics"]):
            reasons.append("benchmark category set differs from baseline")
        if reasons:
            return {
                "status": "incomparable", "comparable": False, "reasons": reasons,
                "baseline_id": baseline_id, "training_authorized": False,
            }

        overall_delta = candidate_metrics["pass_rate"] - baseline["metrics"]["pass_rate"]
        category_deltas = {
            name: candidate_metrics["category_metrics"][name]["pass_rate"] - baseline["metrics"]["category_metrics"][name]["pass_rate"]
            for name in sorted(candidate_metrics["category_metrics"])
        }
        if overall_delta > epsilon:
            outcome = "improved_exact_match"
        elif overall_delta < -epsilon:
            outcome = "regressed_exact_match"
        else:
            outcome = "unchanged_exact_match"
        return {
            "status": outcome,
            "comparable": True,
            "baseline_id": baseline_id,
            "model_id": model_id,
            "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
            "candidate_checkpoint_sha256": checkpoint_sha256,
            "checkpoint_changed": checkpoint_sha256 != baseline["checkpoint_sha256"],
            "suite_sha256": suite_sha256,
            "overall_pass_rate_delta": overall_delta,
            "category_pass_rate_deltas": category_deltas,
            "metric": "exact_match_after_outer_whitespace_trim",
            "semantic_correctness": "not_established_by_exact_match_alone",
            "training_authorized": False,
        }

    def verify_registry(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT baseline_id,record_json,record_sha256 FROM baselines ORDER BY baseline_id").fetchall()
        for baseline_id, rendered, stored_digest in rows:
            actual = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
            if actual != stored_digest:
                return {"status": "tampered", "valid": False, "invalid_baseline_id": baseline_id}
        return {"status": "valid", "valid": True, "baseline_count": len(rows)}
