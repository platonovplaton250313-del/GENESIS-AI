"""Compare safetensors header metadata to an exported architecture schema."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .checkpoint_intake import inspect_checkpoint


def compare_checkpoint_schema(
    *,
    checkpoint_path: str | Path,
    checkpoint_metadata_path: str | Path,
    architecture_schema_path: str | Path,
) -> dict[str, Any]:
    """Compare names/shapes/dtypes without loading tensor data or model code."""
    intake = inspect_checkpoint(checkpoint_path, checkpoint_metadata_path)
    if intake.get("format") != "safetensors":
        return {
            "status": "blocked_opaque_format",
            "compatible": False,
            "reason": "architecture schema comparison requires safetensors metadata; opaque pickle files are not loaded",
            "weights_loaded": False,
            "code_executed": False,
        }
    schema_path = Path(architecture_schema_path)
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("architecture schema is unreadable") from exc
    required = {"schema_version", "model_id", "architecture_id", "tensors"}
    if not isinstance(schema, dict) or set(schema) != required:
        raise ValueError("architecture schema fields are invalid")
    if type(schema["schema_version"]) is not int or schema["schema_version"] != 1:
        raise ValueError("unsupported architecture schema version")
    for field in ("model_id", "architecture_id"):
        if not isinstance(schema[field], str) or not schema[field].strip():
            raise ValueError(f"architecture schema {field} is missing")
    if schema["model_id"] != intake["declared_model_id"] or schema["architecture_id"] != intake["declared_architecture_id"]:
        return {
            "status": "identity_mismatch", "compatible": False,
            "declared_model_id": intake["declared_model_id"], "schema_model_id": schema["model_id"],
            "declared_architecture_id": intake["declared_architecture_id"], "schema_architecture_id": schema["architecture_id"],
            "weights_loaded": False, "code_executed": False,
        }

    expected = schema["tensors"]
    if not isinstance(expected, dict) or not expected:
        raise ValueError("architecture schema tensors must be a non-empty object")
    expected_map: dict[str, dict[str, Any]] = {}
    for name, descriptor in expected.items():
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict) or set(descriptor) != {"dtype", "shape"}:
            raise ValueError("architecture tensor schema entry is invalid")
        if not isinstance(descriptor["dtype"], str) or not isinstance(descriptor["shape"], list):
            raise ValueError("architecture tensor dtype/shape is invalid")
        if any(type(dimension) is not int or dimension < 0 for dimension in descriptor["shape"]):
            raise ValueError("architecture tensor dimensions are invalid")
        expected_map[name] = {"dtype": descriptor["dtype"], "shape": descriptor["shape"]}

    actual_map = {
        item["name"]: {"dtype": item["dtype"], "shape": item["shape"]}
        for item in intake["structural_metadata"]["tensors"]
    }
    missing = sorted(set(expected_map) - set(actual_map))
    unexpected = sorted(set(actual_map) - set(expected_map))
    mismatched = [
        {"name": name, "expected": expected_map[name], "actual": actual_map[name]}
        for name in sorted(set(expected_map) & set(actual_map))
        if expected_map[name] != actual_map[name]
    ]
    compatible = not missing and not unexpected and not mismatched
    return {
        "status": "schema_matches_pending_canonical_loader_review" if compatible else "schema_mismatch",
        "compatible": compatible,
        "tensor_count_expected": len(expected_map),
        "tensor_count_actual": len(actual_map),
        "missing_tensors": missing,
        "unexpected_tensors": unexpected,
        "tensor_mismatches": mismatched,
        "weights_loaded": False,
        "code_executed": False,
        "canonical_model_loader_compatibility_established": False,
        "note": "A metadata match is not a trusted model-loader execution test or proof that this schema came from canonical GENESIS source.",
    }
