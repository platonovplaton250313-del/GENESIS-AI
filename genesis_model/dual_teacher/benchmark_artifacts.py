"""Deterministic, verifiable export manifest for one executed benchmark run."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .runtime_fingerprint import verify_runtime_fingerprint
from .reproducibility_audit import verify_reproducibility_evidence


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_run_manifest(
    *,
    run_id: str,
    model_id: str,
    checkpoint_sha256: str,
    config_sha256: str,
    runtime: dict[str, Any],
    benchmark_report: dict[str, Any],
    reproducibility_evidence: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Export benchmark evidence; this function never runs inference itself."""
    for name, value in (("run_id", run_id), ("model_id", model_id)):
        if not isinstance(value, str) or not value.strip() or len(value) > 160:
            raise ValueError(f"{name} must be non-empty text of at most 160 characters")
    if not _valid_hash(checkpoint_sha256) or not _valid_hash(config_sha256):
        raise ValueError("checkpoint_sha256 and config_sha256 must be lowercase SHA-256 digests")
    runtime_check = verify_runtime_fingerprint(runtime)
    if not runtime_check.get("valid"):
        raise ValueError("runtime must contain a valid GENESIS runtime fingerprint")
    evidence_check = verify_reproducibility_evidence(reproducibility_evidence)
    if not evidence_check.get("valid"):
        raise ValueError("reproducibility_evidence must be valid and hash-bound")
    if not isinstance(benchmark_report, dict):
        raise ValueError("benchmark_report must be an object")
    suite_hash = benchmark_report.get("suite_sha256")
    if not _valid_hash(suite_hash):
        raise ValueError("benchmark report suite_sha256 is missing or invalid")
    if type(benchmark_report.get("case_count")) is not int or benchmark_report["case_count"] <= 0:
        raise ValueError("benchmark report case_count is invalid")
    if type(benchmark_report.get("pass_count")) is not int or not 0 <= benchmark_report["pass_count"] <= benchmark_report["case_count"]:
        raise ValueError("benchmark report pass_count is invalid")
    expected_rate = benchmark_report["pass_count"] / benchmark_report["case_count"]
    rate = benchmark_report.get("pass_rate")
    if type(rate) not in (int, float) or abs(float(rate) - expected_rate) > 1e-12:
        raise ValueError("benchmark report pass_rate does not reconcile with counts")

    # Round-trip through JSON rejects non-serializable values and NaN/Infinity.
    try:
        clean_runtime = json.loads(_canonical(runtime))
        clean_report = json.loads(_canonical(benchmark_report))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("runtime and benchmark report must be finite JSON data") from exc

    payload = {
        "schema_version": 2,
        "contract": "genesis.benchmark_run_manifest.v2",
        "run_id": run_id.strip(),
        "model_id": model_id.strip(),
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": config_sha256,
        "runtime": clean_runtime,
        "reproducibility_evidence": json.loads(_canonical(reproducibility_evidence)),
        "suite_sha256": suite_hash,
        "benchmark_report_sha256": _sha256_text(_canonical(clean_report)),
        "benchmark_report": clean_report,
    }
    manifest_hash = _sha256_text(_canonical(payload))
    manifest = {**payload, "manifest_sha256": manifest_hash}
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return manifest


def verify_run_manifest(path: str | Path) -> dict[str, Any]:
    """Verify manifest and nested benchmark report hashes after export/reload."""
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"status": "blocked", "valid": False, "reason": type(exc).__name__}
    if not isinstance(manifest, dict) or manifest.get("contract") not in {
        "genesis.benchmark_run_manifest.v1", "genesis.benchmark_run_manifest.v2"
    }:
        return {"status": "invalid", "valid": False, "reason": "unsupported manifest contract"}
    report = manifest.get("benchmark_report")
    if not isinstance(report, dict):
        return {"status": "invalid", "valid": False, "reason": "benchmark report missing"}
    runtime_check = verify_runtime_fingerprint(manifest.get("runtime"))
    schema_v2 = manifest.get("contract") == "genesis.benchmark_run_manifest.v2"
    evidence_check = (verify_reproducibility_evidence(manifest.get("reproducibility_evidence"))
                      if schema_v2 else {"valid": False, "status": "legacy_missing"})
    try:
        report_hash = _sha256_text(_canonical(report))
        payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        manifest_hash = _sha256_text(_canonical(payload))
        report_ok = report_hash == manifest.get("benchmark_report_sha256")
        manifest_ok = manifest_hash == manifest.get("manifest_sha256")
        suite_ok = report.get("suite_sha256") == manifest.get("suite_sha256")
        case_count = report.get("case_count")
        pass_count = report.get("pass_count")
        pass_rate = report.get("pass_rate")
        metrics_ok = (
            type(case_count) is int and case_count > 0
            and type(pass_count) is int and 0 <= pass_count <= case_count
            and type(pass_rate) in (int, float)
            and abs(float(pass_rate) - pass_count / case_count) <= 1e-12
        )
    except (TypeError, ValueError):
        return {"status": "invalid", "valid": False, "reason": "manifest contains invalid JSON data"}
    valid = (report_ok and manifest_ok and suite_ok and metrics_ok
             and runtime_check.get("valid", False)
             and (not schema_v2 or evidence_check.get("valid", False)))
    return {
        "status": "valid" if valid else "tampered_or_inconsistent",
        "valid": valid,
        "report_hash_matches": report_ok,
        "manifest_hash_matches": manifest_ok,
        "suite_hash_matches": suite_ok,
        "metrics_reconcile": metrics_ok,
        "runtime_fingerprint_valid": runtime_check.get("valid", False),
        "reproducibility_evidence_valid": evidence_check.get("valid", False),
        "reproducible_comparison_allowed": bool(schema_v2 and evidence_check.get("valid", False) and valid),
        "run_id": manifest.get("run_id"),
    }
