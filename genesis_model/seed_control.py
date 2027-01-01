"""Centralized RNG seeding and reproducibility records for GENESIS training.

The module makes no claim that seeds alone guarantee bitwise determinism.
It records applied RNG streams and backend flags so runs can be compared honestly.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

import torch

from .dual_teacher.reproducibility_audit import (
    build_reproducibility_evidence,
    verify_reproducibility_evidence,
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def apply_seed_configuration(seed: int, deterministic_algorithms: bool = False) -> dict[str, Any]:
    """Apply one seed to Python, NumPy (when installed), Torch and available CUDA.

    CUDA's seed is recorded even on CPU-only hosts, but ``cuda_applied`` remains
    false when no CUDA device is available. Python's hash seed cannot be changed
    reliably after interpreter startup and is only observed by the audit layer.
    """
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32-1]")
    if type(deterministic_algorithms) is not bool:
        raise ValueError("deterministic_algorithms must be boolean")

    random.seed(seed)
    numpy_applied = False
    try:
        import numpy as np
        np.random.seed(seed)
        numpy_applied = True
    except ImportError:
        pass

    torch.manual_seed(seed)
    cuda_applied = bool(torch.cuda.is_available())
    if cuda_applied:
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic_algorithms, warn_only=False)
    cudnn = torch.backends.cudnn
    cudnn.deterministic = deterministic_algorithms
    # Benchmark autotuning can select different kernels between runs.
    cudnn.benchmark = False
    cudnn.allow_tf32 = not deterministic_algorithms
    torch.backends.cuda.matmul.allow_tf32 = not deterministic_algorithms

    return {
        "seed_config": {
            "python": seed,
            "numpy": seed,
            "torch": seed,
            "cuda": seed,
        },
        "applied": {
            "python": True,
            "numpy": numpy_applied,
            "torch": True,
            "cuda": cuda_applied,
        },
        "deterministic_algorithms_requested": deterministic_algorithms,
    }


def capture_numpy_rng_state() -> dict[str, Any] | None:
    """Return a weights_only-compatible NumPy RNG state, or None without NumPy."""
    try:
        import numpy as np
    except ImportError:
        return None
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "algorithm": str(algorithm),
        "keys": [int(value) for value in keys.tolist()],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def restore_numpy_rng_state(state: Any) -> bool:
    """Restore a previously captured NumPy RNG state without pickle payloads."""
    if state is None:
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    required = {"algorithm", "keys", "position", "has_gauss", "cached_gaussian"}
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("NumPy RNG state has an unsupported schema")
    if (not isinstance(state["algorithm"], str)
            or not isinstance(state["keys"], list)
            or any(type(value) is not int or not 0 <= value <= 2**32 - 1 for value in state["keys"])
            or type(state["position"]) is not int or not 0 <= state["position"] <= len(state["keys"])
            or type(state["has_gauss"]) is not int or state["has_gauss"] not in (0, 1)
            or type(state["cached_gaussian"]) not in (int, float)
            or not math.isfinite(float(state["cached_gaussian"]))):
        raise ValueError("NumPy RNG state contains invalid values")
    np.random.set_state((state["algorithm"], np.asarray(state["keys"], dtype=np.uint32),
                         state["position"], state["has_gauss"],
                         float(state["cached_gaussian"])))
    return True


def source_revision(source_files: Iterable[str | Path]) -> str:
    """Hash the actual source files used by a run when no trusted Git revision exists."""
    records: list[dict[str, str]] = []
    raw_paths = [Path(item).expanduser() for item in source_files]
    if not raw_paths:
        raise ValueError("source_files must contain at least one path")

    checked_paths: list[Path] = []
    for raw_path in raw_paths:
        # Check the lexical path before resolving it: Path.resolve() would erase
        # evidence that the file (or one of its parent directories) was a symlink.
        absolute_path = Path(os.path.abspath(raw_path))
        ancestors = list(reversed(absolute_path.parents)) + [absolute_path]
        if any(part.is_symlink() for part in ancestors):
            raise ValueError(f"Source file path contains a symlink: {raw_path}")
        try:
            resolved_path = absolute_path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Source file is missing or unreadable: {raw_path}") from exc
        if not resolved_path.is_file():
            raise ValueError(f"Source path is not a regular file: {raw_path}")
        checked_paths.append(resolved_path)

    names = [path.name for path in checked_paths]
    if len(set(names)) != len(names):
        raise ValueError("source_files must have unique basenames for an unambiguous revision")

    for path in sorted(checked_paths, key=lambda item: item.name):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({"name": path.name, "sha256": digest})
    return "sha256:" + hashlib.sha256(_canonical(records).encode("utf-8")).hexdigest()


def _stable_training_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("training_config must be an object")
    # Native pretraining/SFT permit extending only the total number of steps on resume.
    return {key: value for key, value in config.items() if key != "steps"}


def build_training_reproducibility_record(
    *,
    seed_application: dict[str, Any],
    training_config: dict[str, Any],
    source_files: Iterable[str | Path],
) -> dict[str, Any]:
    """Bind applied seed streams, stable config and source hashes into a record."""
    if not isinstance(seed_application, dict):
        raise ValueError("seed_application must be an object")
    if set(seed_application) != {
        "seed_config", "applied", "deterministic_algorithms_requested"
    }:
        raise ValueError("seed_application has an unsupported schema")
    applied = seed_application.get("applied")
    if (not isinstance(applied, dict) or set(applied) != {"python", "numpy", "torch", "cuda"}
            or any(type(value) is not bool for value in applied.values())
            or not applied["python"] or not applied["torch"]):
        raise ValueError("seed_application status is invalid")
    if type(seed_application.get("deterministic_algorithms_requested")) is not bool:
        raise ValueError("deterministic_algorithms_requested must be boolean")
    revision = source_revision(source_files)
    evidence = build_reproducibility_evidence(
        seed_config=seed_application["seed_config"],
        training_config=_stable_training_config(training_config),
        source_revision=revision,
    )
    payload = {
        "schema_version": 1,
        "contract": "genesis.training_reproducibility_record.v1",
        "seed_application": seed_application,
        "source_revision": revision,
        "reproducibility_evidence": evidence,
        "resume_policy": "total_steps_may_extend_only",
    }
    return {**payload, "record_sha256": hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()}


def verify_training_reproducibility_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {"valid": False, "status": "invalid", "reason": "record must be an object"}
    required = {
        "schema_version", "contract", "seed_application", "source_revision",
        "reproducibility_evidence", "resume_policy", "record_sha256",
    }
    if set(record) != required or record.get("schema_version") != 1:
        return {"valid": False, "status": "invalid", "reason": "record schema mismatch"}
    if record.get("contract") != "genesis.training_reproducibility_record.v1":
        return {"valid": False, "status": "invalid", "reason": "unsupported contract"}
    if record.get("resume_policy") != "total_steps_may_extend_only":
        return {"valid": False, "status": "invalid", "reason": "unsupported resume policy"}
    evidence = verify_reproducibility_evidence(record.get("reproducibility_evidence"))
    if not evidence.get("valid"):
        return {"valid": False, "status": "invalid", "reason": "nested reproducibility evidence is invalid"}
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    expected = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    if expected != record.get("record_sha256"):
        return {"valid": False, "status": "tampered", "reason": "record hash mismatch"}
    if record.get("source_revision") != record["reproducibility_evidence"].get("source_revision"):
        return {"valid": False, "status": "invalid", "reason": "source revision binding mismatch"}
    return {"valid": True, "status": "valid", "record_sha256": expected}


def validate_resume_reproducibility_record(
    saved_record: Any,
    *,
    seed_application: dict[str, Any],
    training_config: dict[str, Any],
    source_files: Iterable[str | Path],
) -> dict[str, Any]:
    """Reject resume when seeds, determinism policy, stable config or sources drift."""
    saved_check = verify_training_reproducibility_record(saved_record)
    if not saved_check.get("valid"):
        raise ValueError(f"Cannot resume: saved reproducibility record is {saved_check.get('status')}")
    current = build_training_reproducibility_record(
        seed_application=seed_application,
        training_config=training_config,
        source_files=source_files,
    )
    if saved_record != current:
        raise ValueError("Cannot resume: seed, determinism, training configuration or source revision changed")
    return {"status": "verified", "record_sha256": saved_check["record_sha256"]}
