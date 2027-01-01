"""Bind training data and evaluation suites to immutable provenance evidence."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset_validator import validate_example


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_dataset(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at line {line_number}") from exc
        result = validate_example(row)
        if not result.accepted:
            raise ValueError(f"dataset row {line_number} failed validation")
        row_id = row["id"]
        if row_id in seen_ids:
            raise ValueError(f"duplicate dataset row id at line {line_number}")
        seen_ids.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError("dataset must contain at least one valid row")
    return rows, digest


def _benchmark_suite_hash(cases: list[dict[str, Any]]) -> str:
    return _canonical_hash(cases)


def _example_fingerprint(input_text: str, target_text: str) -> str:
    return _canonical_hash({"input": input_text, "expected": target_text})


def create_provenance_binding(
    *,
    dataset_path: str | Path,
    benchmark_cases: list[dict[str, Any]],
    benchmark_report: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Create a sidecar binding only when dataset/evaluation separation is checked."""
    dataset = Path(dataset_path)
    if not dataset.is_file():
        raise ValueError("training dataset does not exist")
    if not isinstance(benchmark_cases, list) or not benchmark_cases:
        raise ValueError("benchmark_cases must be a non-empty list")
    if not isinstance(benchmark_report, dict):
        raise ValueError("benchmark_report must be an object")

    suite_hash = _benchmark_suite_hash(benchmark_cases)
    if benchmark_report.get("suite_sha256") != suite_hash:
        raise ValueError("benchmark report hash does not match supplied benchmark cases")
    if benchmark_report.get("case_count") != len(benchmark_cases):
        raise ValueError("benchmark report case count does not match supplied cases")

    rows, dataset_hash = _load_dataset(dataset)
    training_fingerprints = {
        _example_fingerprint(row["input"], row["target"])
        for row in rows
    }
    evaluation_fingerprints: set[str] = set()
    for case in benchmark_cases:
        if not isinstance(case, dict) or not isinstance(case.get("input"), str) or not isinstance(case.get("expected"), str):
            raise ValueError("benchmark cases require text input and expected fields")
        evaluation_fingerprints.add(_example_fingerprint(case["input"], case["expected"]))
    overlap = training_fingerprints & evaluation_fingerprints
    if overlap:
        raise ValueError("training/evaluation leakage detected")

    teacher_provenance: list[dict[str, Any]] = []
    missing_request_ids = 0
    for row in rows:
        for teacher in row["teachers"]:
            request_id = teacher.get("request_id")
            if not isinstance(request_id, str) or not request_id.strip():
                missing_request_ids += 1
            teacher_provenance.append({
                "row_id": row["id"],
                "provider": teacher["provider"],
                "model": teacher["model"],
                "request_id": request_id if isinstance(request_id, str) else None,
            })

    binding = {
        "schema_version": 1,
        "contract": "genesis.dataset_benchmark_provenance.v1",
        "status": "bound_pending_manual_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset": {
            "path_name": dataset.name,
            "sha256": dataset_hash,
            "row_count": len(rows),
            "unique_row_ids": len({row["id"] for row in rows}),
        },
        "evaluation_suite": {
            "suite_id": benchmark_report.get("suite_id"),
            "suite_sha256": suite_hash,
            "case_count": len(benchmark_cases),
            "metric": benchmark_report.get("metric"),
        },
        "teacher_provenance": teacher_provenance,
        "teacher_records_missing_request_id": missing_request_ids,
        "training_evaluation_overlap_count": 0,
        "training_data_separation_checked": True,
        "training_authorized": False,
        "note": "Hash binding and overlap checks do not replace rights review, independent verification, or human approval.",
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(binding, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return binding


def verify_provenance_binding(
    *,
    dataset_path: str | Path,
    benchmark_cases: list[dict[str, Any]],
    binding_path: str | Path,
) -> dict[str, Any]:
    """Verify that current dataset and evaluation cases still match the sidecar."""
    binding_file = Path(binding_path)
    if not binding_file.is_file():
        return {"status": "blocked", "valid": False, "reason": "binding file missing"}
    try:
        binding = json.loads(binding_file.read_text(encoding="utf-8"))
        _, dataset_hash = _load_dataset(Path(dataset_path))
        suite_hash = _benchmark_suite_hash(benchmark_cases)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return {"status": "blocked", "valid": False, "reason": type(exc).__name__}

    dataset_ok = binding.get("training_dataset", {}).get("sha256") == dataset_hash
    suite_ok = binding.get("evaluation_suite", {}).get("suite_sha256") == suite_hash
    separation_ok = binding.get("training_evaluation_overlap_count") == 0 and binding.get("training_data_separation_checked") is True
    valid = dataset_ok and suite_ok and separation_ok
    return {
        "status": "valid_pending_manual_review" if valid else "stale_or_invalid",
        "valid": valid,
        "dataset_hash_matches": dataset_ok,
        "benchmark_hash_matches": suite_ok,
        "separation_evidence_valid": separation_ok,
        "training_authorized": False,
    }
