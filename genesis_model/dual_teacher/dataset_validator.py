from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .types import ValidationResult

_SECRET = re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}")
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()\-]{8,}\d)(?!\w)")


def _string_values(value: Any):
    """Yield all nested string values so metadata is scanned as well as text."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for nested in value.values():
            yield from _string_values(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _string_values(nested)


def validate_example(row: Any, *, max_chars: int = 50000) -> ValidationResult:
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if not isinstance(row, dict):
        return ValidationResult(
            accepted=False,
            reasons=["example must be a JSON object"],
            checks={"schema": False, "object_type": False},
            quality_score=0.0,
        )

    reasons: list[str] = []
    checks: dict[str, bool] = {}
    required = {"id", "input", "target", "category", "provenance", "teachers", "verification"}
    checks["schema"] = required.issubset(row)
    if not checks["schema"]:
        reasons.append("missing required fields")

    checks["id"] = isinstance(row.get("id"), str) and bool(row["id"].strip())
    if not checks["id"]:
        reasons.append("invalid id")
    checks["category"] = isinstance(row.get("category"), str) and bool(row["category"].strip())
    if not checks["category"]:
        reasons.append("invalid category")

    for key in ("input", "target"):
        value = row.get(key)
        checks[f"{key}_text"] = isinstance(value, str) and bool(value.strip()) and len(value) <= max_chars
        if not checks[f"{key}_text"]:
            reasons.append(f"invalid {key}")

    all_strings = list(_string_values(row))
    checks["secret_scan"] = not any(_SECRET.search(value) for value in all_strings)
    if not checks["secret_scan"]:
        reasons.append("possible secret detected")
    checks["personal_data_scan"] = not any(
        _EMAIL.search(value) or _PHONE.search(value) for value in all_strings
    )
    if not checks["personal_data_scan"]:
        reasons.append("possible personal email/phone detected")

    verification = row.get("verification")
    verification = verification if isinstance(verification, dict) else {}
    checks["verified_status"] = verification.get("status") == "verified"
    if not checks["verified_status"]:
        reasons.append("example lacks independent verified status")

    provenance = row.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    checks["rights_review"] = provenance.get("rights_review") is True
    if not checks["rights_review"]:
        reasons.append("rights review not confirmed")
    source = provenance.get("source")
    checks["source_provenance"] = isinstance(source, str) and bool(source.strip())
    if not checks["source_provenance"]:
        reasons.append("source provenance missing")
    checks["human_quality_review"] = provenance.get("quality_review") is True
    if not checks["human_quality_review"]:
        reasons.append("human quality review missing")

    evidence = verification.get("evidence")
    checks["verification_evidence"] = isinstance(evidence, str) and len(evidence.strip()) >= 8
    if not checks["verification_evidence"]:
        reasons.append("independent verification evidence missing")

    teachers = row.get("teachers")
    checks["teachers_present"] = (
        isinstance(teachers, list)
        and len(teachers) >= 1
        and all(
            isinstance(teacher, dict)
            and isinstance(teacher.get("provider"), str)
            and bool(teacher["provider"].strip())
            and isinstance(teacher.get("model"), str)
            and bool(teacher["model"].strip())
            for teacher in teachers
        )
    )
    if not checks["teachers_present"]:
        reasons.append("teacher provider/model provenance missing")

    score = sum(checks.values()) / max(1, len(checks))
    return ValidationResult(not reasons, reasons, checks, round(score, 3))
