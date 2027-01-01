"""Deterministic architecture tensor-schema exporter and verifier."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .checkpoint_intake import SAFE_DTYPES


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def build_architecture_schema(
    *,
    model_id: str,
    architecture_id: str,
    source_revision: str,
    exporter_id: str,
    tensors: list[dict[str, Any]],
    output_path: str | Path,
) -> dict[str, Any]:
    """Export metadata supplied by a trusted model implementation; no weights are read."""
    for field, value in (("model_id", model_id), ("architecture_id", architecture_id),
                         ("source_revision", source_revision), ("exporter_id", exporter_id)):
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError(f"{field} must be non-empty text of at most 256 characters")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("tensors must be a non-empty list")

    normalized: dict[str, dict[str, Any]] = {}
    for tensor in tensors:
        if not isinstance(tensor, dict) or set(tensor) != {"name", "dtype", "shape"}:
            raise ValueError("each tensor entry must contain exactly name, dtype and shape")
        name, dtype, shape = tensor["name"], tensor["dtype"], tensor["shape"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tensor name must be non-empty text")
        if name in normalized:
            raise ValueError(f"duplicate tensor name: {name}")
        if dtype not in SAFE_DTYPES:
            raise ValueError(f"unsupported tensor dtype: {dtype!r}")
        if not isinstance(shape, list) or any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError(f"invalid tensor shape: {name}")
        normalized[name] = {"dtype": dtype, "shape": shape}

    payload = {
        "schema_version": 1,
        "contract": "genesis.architecture_tensor_schema.v1",
        "model_id": model_id.strip(),
        "architecture_id": architecture_id.strip(),
        "source_revision": source_revision.strip(),
        "exporter_id": exporter_id.strip(),
        "tensors": dict(sorted(normalized.items())),
    }
    schema_hash = _digest(payload)
    document = {**payload, "schema_sha256": schema_hash}
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return document


def verify_architecture_schema(path: str | Path) -> dict[str, Any]:
    """Verify schema structure and deterministic hash; does not prove source provenance."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"status": "blocked", "valid": False, "reason": type(exc).__name__}
    required = {"schema_version", "contract", "model_id", "architecture_id", "source_revision", "exporter_id", "tensors", "schema_sha256"}
    if not isinstance(document, dict) or set(document) != required:
        return {"status": "invalid", "valid": False, "reason": "schema fields are invalid"}
    if document.get("schema_version") != 1 or document.get("contract") != "genesis.architecture_tensor_schema.v1":
        return {"status": "invalid", "valid": False, "reason": "unsupported schema contract"}
    payload = {key: value for key, value in document.items() if key != "schema_sha256"}
    try:
        expected = _digest(payload)
    except (TypeError, ValueError):
        return {"status": "invalid", "valid": False, "reason": "schema contains invalid JSON values"}
    hash_ok = expected == document.get("schema_sha256")
    tensors = document.get("tensors")
    structure_ok = isinstance(tensors, dict) and bool(tensors)
    if structure_ok:
        for name, descriptor in tensors.items():
            if not isinstance(name, str) or not name or not isinstance(descriptor, dict) or set(descriptor) != {"dtype", "shape"}:
                structure_ok = False
                break
            if descriptor["dtype"] not in SAFE_DTYPES or not isinstance(descriptor["shape"], list) or any(type(dimension) is not int or dimension < 0 for dimension in descriptor["shape"]):
                structure_ok = False
                break
    valid = hash_ok and structure_ok
    return {
        "status": "valid_pending_source_provenance_review" if valid else "invalid_or_tampered",
        "valid": valid,
        "schema_hash_matches": hash_ok,
        "tensor_schema_valid": structure_ok,
        "tensor_count": len(tensors) if isinstance(tensors, dict) else 0,
        "source_revision": document.get("source_revision"),
        "exporter_id": document.get("exporter_id"),
        "canonical_source_provenance_verified": False,
    }
