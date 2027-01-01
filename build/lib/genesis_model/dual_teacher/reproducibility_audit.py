"""Seed, determinism and runtime-drift evidence for comparable GENESIS runs.

This module records settings; it does not change global RNG or backend state.
The training process must apply seeds/settings before calling the builder.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from .runtime_fingerprint import (
    REQUIRED_FIELDS as RUNTIME_REQUIRED_FIELDS,
    verify_runtime_fingerprint,
)

SEED_FIELDS = ("python", "numpy", "torch", "cuda")
DETERMINISM_FIELDS = (
    "torch_available",
    "torch_deterministic_algorithms",
    "cudnn_available",
    "cudnn_deterministic",
    "cudnn_benchmark",
    "cudnn_allow_tf32",
    "cuda_matmul_allow_tf32",
    "python_hash_seed",
    "cublas_workspace_config",
)
CRITICAL_RUNTIME_FIELDS = {
    "python_version", "torch_version", "torch_cuda_version", "cuda_available",
    "cuda_device_count", "cuda_devices", "device_backend", "platform_machine",
}
MAJOR_RUNTIME_FIELDS = set(RUNTIME_REQUIRED_FIELDS) - CRITICAL_RUNTIME_FIELDS - {
    "platform_release",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def capture_determinism_settings() -> dict[str, Any]:
    """Read actual process flags without modifying them or exposing secrets."""
    flags: dict[str, Any] = {
        "torch_available": False,
        "torch_deterministic_algorithms": None,
        "cudnn_available": False,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
        "cudnn_allow_tf32": None,
        "cuda_matmul_allow_tf32": None,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    try:
        import torch
        flags.update({
            "torch_available": True,
            "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        })
        cudnn = torch.backends.cudnn
        flags.update({
            "cudnn_available": bool(cudnn.is_available()),
            "cudnn_deterministic": bool(cudnn.deterministic),
            "cudnn_benchmark": bool(cudnn.benchmark),
            "cudnn_allow_tf32": bool(cudnn.allow_tf32),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        })
    except Exception:
        # Missing or broken torch is retained as explicit incomplete evidence.
        pass
    return flags


def build_reproducibility_evidence(
    *,
    seed_config: dict[str, Any],
    training_config: dict[str, Any],
    source_revision: str,
) -> dict[str, Any]:
    """Create a hash-bound record of seed coverage, training config and flags."""
    if not isinstance(seed_config, dict) or set(seed_config) != set(SEED_FIELDS):
        raise ValueError(f"seed_config must contain exactly: {', '.join(SEED_FIELDS)}")
    for key, value in seed_config.items():
        if type(value) is not int or value < 0 or value > 2**32 - 1:
            raise ValueError(f"seed_config[{key!r}] must be an integer in [0, 2**32-1]")
    if not isinstance(training_config, dict) or not training_config:
        raise ValueError("training_config must be a non-empty object")
    if (not isinstance(source_revision, str) or not source_revision.strip()
            or len(source_revision) > 160):
        raise ValueError("source_revision must be non-empty text of at most 160 characters")

    # JSON round-trip rejects non-finite numbers and non-serializable config values.
    try:
        clean_config = json.loads(_canonical(training_config))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("training_config must contain finite JSON-compatible values") from exc
    determinism = capture_determinism_settings()
    payload = {
        "schema_version": 1,
        "contract": "genesis.reproducibility_evidence.v1",
        "seed_config": dict(seed_config),
        "training_config_sha256": _sha256(clean_config),
        "source_revision": source_revision.strip(),
        "determinism": determinism,
    }
    return {**payload, "evidence_sha256": _sha256(payload)}


def verify_reproducibility_evidence(evidence: Any) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        return {"status": "invalid", "valid": False, "reason": "evidence must be an object"}
    required = {
        "schema_version", "contract", "seed_config", "training_config_sha256",
        "source_revision", "determinism", "evidence_sha256",
    }
    if set(evidence) != required:
        return {"status": "invalid", "valid": False, "reason": "evidence fields do not match schema"}
    if evidence.get("schema_version") != 1 or evidence.get("contract") != "genesis.reproducibility_evidence.v1":
        return {"status": "invalid", "valid": False, "reason": "unsupported evidence contract"}
    seeds = evidence.get("seed_config")
    if (not isinstance(seeds, dict) or set(seeds) != set(SEED_FIELDS)
            or any(type(v) is not int or not 0 <= v <= 2**32 - 1 for v in seeds.values())):
        return {"status": "invalid", "valid": False, "reason": "seed configuration is invalid"}
    if not _valid_sha256(evidence.get("training_config_sha256")):
        return {"status": "invalid", "valid": False, "reason": "training configuration hash is invalid"}
    if (not isinstance(evidence.get("source_revision"), str)
            or not evidence["source_revision"].strip()):
        return {"status": "invalid", "valid": False, "reason": "source revision is invalid"}
    flags = evidence.get("determinism")
    if not isinstance(flags, dict) or set(flags) != set(DETERMINISM_FIELDS):
        return {"status": "invalid", "valid": False, "reason": "determinism fields are invalid"}
    for name in ("torch_available", "cudnn_available"):
        if type(flags.get(name)) is not bool:
            return {"status": "invalid", "valid": False, "reason": f"{name} must be boolean"}
    for name in ("torch_deterministic_algorithms", "cudnn_deterministic", "cudnn_benchmark",
                 "cudnn_allow_tf32", "cuda_matmul_allow_tf32"):
        if flags.get(name) is not None and type(flags[name]) is not bool:
            return {"status": "invalid", "valid": False, "reason": f"{name} must be boolean or null"}
    for name in ("python_hash_seed", "cublas_workspace_config"):
        if flags.get(name) is not None and not isinstance(flags[name], str):
            return {"status": "invalid", "valid": False, "reason": f"{name} must be string or null"}
    payload = {key: value for key, value in evidence.items() if key != "evidence_sha256"}
    try:
        expected = _sha256(payload)
    except (TypeError, ValueError):
        return {"status": "invalid", "valid": False, "reason": "evidence contains invalid JSON values"}
    valid = expected == evidence.get("evidence_sha256")
    return {"status": "valid" if valid else "tampered", "valid": valid,
            "evidence_sha256": expected}


def compare_run_reproducibility(
    *,
    reference_runtime: dict[str, Any],
    candidate_runtime: dict[str, Any],
    reference_evidence: dict[str, Any],
    candidate_evidence: dict[str, Any],
    reference_suite_sha256: str,
    candidate_suite_sha256: str,
) -> dict[str, Any]:
    """Block metric comparison whenever suite or reproducibility inputs differ."""
    runtime_checks = (verify_runtime_fingerprint(reference_runtime),
                      verify_runtime_fingerprint(candidate_runtime))
    evidence_checks = (verify_reproducibility_evidence(reference_evidence),
                       verify_reproducibility_evidence(candidate_evidence))
    if not all(item.get("valid") for item in (*runtime_checks, *evidence_checks)):
        return {
            "status": "blocked", "comparable": False, "severity": "critical",
            "reason": "runtime fingerprint or reproducibility evidence failed validation",
            "runtime_valid": [item.get("valid", False) for item in runtime_checks],
            "evidence_valid": [item.get("valid", False) for item in evidence_checks],
        }

    differences: list[dict[str, Any]] = []
    if not _valid_sha256(reference_suite_sha256) or not _valid_sha256(candidate_suite_sha256):
        return {"status": "blocked", "comparable": False, "severity": "critical",
                "reason": "benchmark suite hash is invalid", "differences": []}
    if reference_suite_sha256 != candidate_suite_sha256:
        differences.append({"field": "suite_sha256", "severity": "critical",
                            "reference": reference_suite_sha256,
                            "candidate": candidate_suite_sha256})

    for field in ("seed_config", "training_config_sha256", "source_revision", "determinism"):
        left, right = reference_evidence[field], candidate_evidence[field]
        if left != right:
            differences.append({"field": field, "severity": "critical",
                                "reference": left, "candidate": right})

    for field in RUNTIME_REQUIRED_FIELDS:
        left, right = reference_runtime.get(field), candidate_runtime.get(field)
        if left != right:
            if field in CRITICAL_RUNTIME_FIELDS:
                severity = "critical"
            elif field == "platform_release":
                severity = "minor"
            else:
                severity = "major"
            differences.append({"field": f"runtime.{field}", "severity": severity,
                                "reference": left, "candidate": right})

    severities = {item["severity"] for item in differences}
    # Strictly comparable means identical training, seed, runtime and evaluation inputs.
    comparable = not differences
    if comparable:
        status, severity = "comparable", "none"
    else:
        severity = "critical" if "critical" in severities else ("major" if "major" in severities else "minor")
        status = "incomparable"
    return {
        "status": status,
        "comparable": comparable,
        "severity": severity,
        "reason": "all reproducibility inputs match" if comparable
                  else "performance comparison blocked because reproducibility inputs differ",
        "differences": differences,
        "reference_runtime_sha256": reference_runtime["fingerprint_sha256"],
        "candidate_runtime_sha256": candidate_runtime["fingerprint_sha256"],
        "reference_evidence_sha256": reference_evidence["evidence_sha256"],
        "candidate_evidence_sha256": candidate_evidence["evidence_sha256"],
    }
