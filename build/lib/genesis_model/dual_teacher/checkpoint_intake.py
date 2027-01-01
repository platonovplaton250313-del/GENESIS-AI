"""Read-only checkpoint integrity intake; never unpickles or loads model weights."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
OPAQUE_FORMATS = {".pt": "pytorch_pickle_opaque", ".pth": "pytorch_pickle_opaque", ".ckpt": "pytorch_pickle_opaque", ".bin": "pytorch_pickle_opaque"}
SAFE_DTYPES = {"F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "BOOL", "F8_E4M3FN", "F8_E5M2"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_safetensors_header(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size < 8:
        raise ValueError("safetensors file is shorter than its header prefix")
    with path.open("rb") as stream:
        prefix = stream.read(8)
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size <= 1 or header_size > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError("safetensors header length is invalid or exceeds the safety limit")
        if 8 + header_size > size:
            raise ValueError("safetensors header extends beyond end of file")
        raw_header = stream.read(header_size)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("safetensors header is not valid UTF-8 JSON") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header root must be an object")

    data_size = size - 8 - header_size
    intervals: list[tuple[int, int]] = []
    tensor_descriptors: list[dict[str, Any]] = []
    tensor_count = 0
    for name, descriptor in header.items():
        if name == "__metadata__":
            if not isinstance(descriptor, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in descriptor.items()):
                raise ValueError("safetensors metadata must map strings to strings")
            continue
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict):
            raise ValueError("safetensors tensor descriptor is invalid")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if dtype not in SAFE_DTYPES:
            raise ValueError(f"unsupported safetensors dtype: {dtype!r}")
        if not isinstance(shape, list) or any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError("safetensors tensor shape is invalid")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(value) is not int for value in offsets):
            raise ValueError("safetensors data_offsets are invalid")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError("safetensors data_offsets exceed tensor data section")
        intervals.append((start, end))
        tensor_descriptors.append({"name": name, "dtype": dtype, "shape": shape})
        tensor_count += 1
    if tensor_count == 0:
        raise ValueError("safetensors header contains no tensor entries")
    nonempty = sorted((start, end) for start, end in intervals if end > start)
    for previous, current in zip(nonempty, nonempty[1:]):
        if current[0] < previous[1]:
            raise ValueError("safetensors tensor data ranges overlap")
    return {
        "header_bytes": header_size,
        "tensor_count": tensor_count,
        "tensor_data_bytes": data_size,
        "tensors": sorted(tensor_descriptors, key=lambda item: item["name"]),
    }


def inspect_checkpoint(checkpoint_path: str | Path, metadata_path: str | Path) -> dict[str, Any]:
    """Verify a checkpoint against a declared JSON manifest without loading it."""
    checkpoint = Path(checkpoint_path)
    metadata_file = Path(metadata_path)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise ValueError("checkpoint must be a regular non-symlink file")
    if metadata_file.is_symlink() or not metadata_file.is_file():
        raise ValueError("checkpoint metadata must be a regular non-symlink file")
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("checkpoint metadata is unreadable") from exc
    required = {"schema_version", "model_id", "architecture_id", "format", "sha256", "size_bytes"}
    if not isinstance(metadata, dict) or set(metadata) != required:
        raise ValueError("checkpoint metadata schema is invalid")
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1:
        raise ValueError("unsupported checkpoint metadata schema")
    for field in ("model_id", "architecture_id"):
        if not isinstance(metadata[field], str) or not metadata[field].strip():
            raise ValueError(f"checkpoint {field} is missing")
    actual_size = checkpoint.stat().st_size
    actual_hash = _sha256_file(checkpoint)
    if metadata["size_bytes"] != actual_size:
        raise ValueError("checkpoint size does not match metadata")
    if metadata["sha256"] != actual_hash:
        raise ValueError("checkpoint SHA-256 does not match metadata")

    suffix = checkpoint.suffix.lower()
    structural: dict[str, Any] | None = None
    if suffix == ".safetensors":
        if metadata["format"] != "safetensors":
            raise ValueError("checkpoint format does not match .safetensors extension")
        structural = _inspect_safetensors_header(checkpoint)
        status = "integrity_and_safetensors_header_verified_pending_model_loader"
    elif suffix in OPAQUE_FORMATS:
        if metadata["format"] != OPAQUE_FORMATS[suffix]:
            raise ValueError("opaque checkpoint format does not match file extension")
        status = "opaque_checkpoint_hash_verified_pending_safe_loader_review"
    else:
        raise ValueError("unsupported checkpoint extension")

    return {
        "schema_version": 1,
        "status": status,
        "checkpoint_file": checkpoint.name,
        "checkpoint_sha256": actual_hash,
        "size_bytes": actual_size,
        "declared_model_id": metadata["model_id"],
        "declared_architecture_id": metadata["architecture_id"],
        "format": metadata["format"],
        "structural_metadata": structural,
        "file_hash_verified": True,
        "declared_identity_verified_against_model_weights": False,
        "model_loader_compatibility_established": False,
        "code_executed": False,
        "weights_loaded": False,
        "training_authorized": False,
        "note": "The manifest declares model identity; only a trusted canonical loader can verify tensor names/shapes against the actual GENESIS architecture.",
    }
