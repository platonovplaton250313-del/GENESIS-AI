"""Deterministic runtime fingerprint and environment reproducibility comparison."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from typing import Any

PACKAGE_NAMES = ("torch", "numpy", "safetensors", "transformers", "tokenizers", "accelerate", "datasets", "sentencepiece")
REQUIRED_FIELDS = (
    "python_version", "python_implementation", "platform_system", "platform_release", "platform_machine",
    "torch_version", "torch_cuda_version", "cuda_available", "cuda_device_count", "cuda_devices",
    "device_backend", "packages", "torch_num_threads", "deterministic_algorithms",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def build_runtime_fingerprint() -> dict[str, Any]:
    """Capture reproducibility-relevant environment metadata without secrets."""
    packages: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    torch_version = None
    torch_cuda_version = None
    cuda_available = False
    cuda_device_count = 0
    device_backend = "cpu"
    torch_num_threads = None
    deterministic_algorithms = None
    cuda_devices: list[dict[str, Any]] = []
    try:
        import torch
        torch_version = torch.__version__
        torch_cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = int(torch.cuda.device_count())
        torch_num_threads = int(torch.get_num_threads())
        deterministic_algorithms = bool(torch.are_deterministic_algorithms_enabled())
        if cuda_available:
            device_backend = "cuda"
            for index in range(cuda_device_count):
                properties = torch.cuda.get_device_properties(index)
                cuda_devices.append({
                    "index": index,
                    "name": properties.name,
                    "compute_capability": [int(properties.major), int(properties.minor)],
                    "total_memory_bytes": int(properties.total_memory),
                })
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_backend = "mps"
    except Exception as exc:
        packages["torch_probe_error"] = type(exc).__name__

    payload = {
        "schema_version": 1,
        "contract": "genesis.runtime_fingerprint.v1",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "platform_machine": platform.machine(),
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_devices": cuda_devices,
        "device_backend": device_backend,
        "packages": packages,
        "torch_num_threads": torch_num_threads,
        "deterministic_algorithms": deterministic_algorithms,
    }
    payload["fingerprint_sha256"] = _hash(payload)
    return payload


def verify_runtime_fingerprint(fingerprint: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(fingerprint, dict):
        return {"status": "invalid", "valid": False, "reason": "fingerprint must be an object"}
    required = set(REQUIRED_FIELDS) | {"schema_version", "contract", "platform_release", "cuda_devices", "fingerprint_sha256"}
    if not required.issubset(fingerprint):
        return {"status": "incomplete", "valid": False, "missing_fields": sorted(required - set(fingerprint))}
    if fingerprint.get("schema_version") != 1 or fingerprint.get("contract") != "genesis.runtime_fingerprint.v1":
        return {"status": "invalid", "valid": False, "reason": "unsupported runtime fingerprint contract"}
    string_fields = ("python_version", "python_implementation", "platform_system", "platform_release", "platform_machine", "device_backend")
    if any(not isinstance(fingerprint.get(field), str) or not fingerprint[field] for field in string_fields):
        return {"status": "invalid", "valid": False, "reason": "runtime string fields are invalid"}
    if type(fingerprint.get("cuda_available")) is not bool or type(fingerprint.get("cuda_device_count")) is not int or fingerprint["cuda_device_count"] < 0:
        return {"status": "invalid", "valid": False, "reason": "runtime accelerator fields are invalid"}
    if not isinstance(fingerprint.get("cuda_devices"), list) or not isinstance(fingerprint.get("packages"), dict):
        return {"status": "invalid", "valid": False, "reason": "runtime package/device metadata is invalid"}
    if fingerprint.get("torch_version") is not None and not isinstance(fingerprint["torch_version"], str):
        return {"status": "invalid", "valid": False, "reason": "torch version field is invalid"}
    if fingerprint.get("torch_cuda_version") is not None and not isinstance(fingerprint["torch_cuda_version"], str):
        return {"status": "invalid", "valid": False, "reason": "torch CUDA version field is invalid"}
    if fingerprint.get("torch_num_threads") is not None and (type(fingerprint["torch_num_threads"]) is not int or fingerprint["torch_num_threads"] < 1):
        return {"status": "invalid", "valid": False, "reason": "torch thread count is invalid"}
    if fingerprint.get("deterministic_algorithms") is not None and type(fingerprint["deterministic_algorithms"]) is not bool:
        return {"status": "invalid", "valid": False, "reason": "determinism flag is invalid"}
    if any(value is not None and not isinstance(value, str) for value in fingerprint["packages"].values()):
        return {"status": "invalid", "valid": False, "reason": "package version metadata is invalid"}
    payload = {key: value for key, value in fingerprint.items() if key != "fingerprint_sha256"}
    try:
        expected = _hash(payload)
    except (TypeError, ValueError):
        return {"status": "invalid", "valid": False, "reason": "fingerprint contains invalid JSON values"}
    valid = expected == fingerprint.get("fingerprint_sha256")
    return {"status": "valid" if valid else "tampered", "valid": valid, "fingerprint_sha256": expected}


def compare_runtime_fingerprints(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    ref_check = verify_runtime_fingerprint(reference)
    cand_check = verify_runtime_fingerprint(candidate)
    if not ref_check.get("valid") or not cand_check.get("valid"):
        return {"status": "blocked", "reproducible": False, "reference_valid": ref_check.get("valid", False),
                "candidate_valid": cand_check.get("valid", False)}
    differences = {
        field: {"reference": reference.get(field), "candidate": candidate.get(field)}
        for field in REQUIRED_FIELDS
        if reference.get(field) != candidate.get(field)
    }
    return {
        "status": "reproducible_environment" if not differences else "environment_mismatch",
        "reproducible": not differences,
        "differences": differences,
        "reference_fingerprint_sha256": reference["fingerprint_sha256"],
        "candidate_fingerprint_sha256": candidate["fingerprint_sha256"],
    }
