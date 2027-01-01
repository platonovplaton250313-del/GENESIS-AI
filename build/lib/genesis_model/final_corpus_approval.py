"""Final corpus approval gate for GENESIS AI M5.1.4.

This module is deliberately dependency-free and read-only during audit. It
validates a schema-v2 dataset intake receipt, exact catalog/manifest/document
hash bindings, metadata consistency, and a separate explicit human approval
record. It does not authenticate sources or determine legal rights.

It never starts training and never authorizes a training run. A passing result
only records that the corpus passed this final approval boundary; M5.1.5 must
still run the existing M5 readiness and hardware preflight gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SPLITS = {"train", "validation", "test"}
MANIFEST_FIELDS = {
    "path", "source", "license", "language", "split", "collected_on", "preprocessing",
}
RECEIPT_FIELDS = {
    "path", "source", "declared_license", "rights_evidence", "review_status",
    "reviewed_by", "content_sha256",
}
APPROVAL_SCHEMA_VERSION = 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is unreadable: {type(exc).__name__}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be a JSON object")
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _resolve_inside(root: Path, relative: str, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = Path(relative)
    if candidate.is_absolute() or "\\" in relative or any(part in {"", ".", ".."} for part in candidate.parts):
        raise ValueError(f"{label} must be a safe relative path")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} escapes the dataset directory")
    return resolved


def _add(checks: list[dict[str, str]], name: str, status: str, detail: str) -> None:
    checks.append({"name": name, "status": status, "detail": detail})


def audit_final_corpus_approval(
    manifest_path: str | Path,
    *,
    receipt_path: str | Path | None = None,
    approval_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit final corpus inputs and optional human approval record."""
    manifest_file = Path(manifest_path).resolve()
    receipt_file = Path(receipt_path).resolve() if receipt_path else manifest_file.parent / "dataset_intake_receipt.json"
    approval_file = Path(approval_path).resolve() if approval_path else manifest_file.parent / "final_corpus_approval.json"
    checks: list[dict[str, str]] = []
    manifest: dict[str, Any] | None = None
    receipt: dict[str, Any] | None = None
    manifest_hash: str | None = None
    receipt_hash: str | None = None
    split_counts = {split: 0 for split in sorted(SPLITS)}

    try:
        if not manifest_file.is_file():
            raise ValueError("Reviewed dataset manifest is missing")
        manifest = _read_json(manifest_file, "Manifest")
        manifest_hash = _sha256_file(manifest_file)
        datasets = manifest.get("datasets")
        if type(manifest.get("version")) is not int or manifest.get("version") != 1 or not isinstance(datasets, list) or not datasets:
            raise ValueError("Manifest must contain version=1 and a non-empty datasets list")
        seen_paths: set[str] = set()
        for index, row in enumerate(datasets):
            if not isinstance(row, dict) or set(row) != MANIFEST_FIELDS:
                raise ValueError(f"Manifest record {index} has an invalid field set")
            if any(not isinstance(row[key], str) or not row[key].strip() for key in MANIFEST_FIELDS):
                raise ValueError(f"Manifest record {index} contains an empty/non-text field")
            if row["split"] not in SPLITS:
                raise ValueError(f"Manifest record {index} has an unsupported split")
            if row["path"] in seen_paths:
                raise ValueError(f"Manifest contains duplicate path: {row['path']}")
            seen_paths.add(row["path"])
            document = _resolve_inside(manifest_file.parent, row["path"], f"Manifest record {index} path")
            if not document.is_file():
                raise ValueError(f"Manifest document is missing: {row['path']}")
            raw = document.read_bytes()
            if not raw or b"\x00" in raw:
                raise ValueError(f"Manifest document is empty or contains NUL: {row['path']}")
            raw.decode("utf-8")
            split_counts[row["split"]] += 1
        missing_splits = sorted(split for split, count in split_counts.items() if count == 0)
        if missing_splits:
            raise ValueError("Manifest is missing required split(s): " + ", ".join(missing_splits))
        _add(checks, "manifest_structure_and_documents", "pass", f"{len(datasets)} records; all three splits present; UTF-8 documents readable")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        _add(checks, "manifest_structure_and_documents", "blocked", str(exc))

    if manifest is not None and manifest_hash is not None:
        try:
            receipt = _read_json(receipt_file, "Intake receipt")
            receipt_hash = _sha256_file(receipt_file)
            if type(receipt.get("schema_version")) is not int or receipt.get("schema_version") != 2:
                raise ValueError("Intake receipt must use schema_version=2; regenerate it from the reviewed catalog")
            if receipt.get("manifest_sha256") != manifest_hash:
                raise ValueError("Manifest SHA-256 does not match the schema-v2 intake receipt")
            catalog_rel = receipt.get("catalog_path")
            catalog_file = _resolve_inside(manifest_file.parent, catalog_rel, "Receipt catalog_path")
            if not catalog_file.is_file():
                raise ValueError("Source catalog referenced by receipt is missing")
            catalog_hash = _sha256_file(catalog_file)
            if receipt.get("catalog_sha256") != catalog_hash:
                raise ValueError("Catalog SHA-256 does not match the schema-v2 intake receipt")
            catalog = _read_json(catalog_file, "Source catalog")
            catalog_records = catalog.get("records")
            if type(catalog.get("version")) is not int or catalog.get("version") != 1 or not isinstance(catalog_records, list):
                raise ValueError("Source catalog schema is invalid")
            receipt_records = receipt.get("records")
            if not isinstance(receipt_records, list):
                raise ValueError("Receipt records must be a list")
            manifest_records = manifest["datasets"]
            if len(receipt_records) != len(manifest_records) or len(catalog_records) != len(manifest_records):
                raise ValueError("Catalog, receipt and manifest record counts differ")
            receipt_index: dict[str, dict[str, Any]] = {}
            catalog_index: dict[str, dict[str, Any]] = {}
            for index, item in enumerate(receipt_records):
                if not isinstance(item, dict) or set(item) != RECEIPT_FIELDS:
                    raise ValueError(f"Receipt record {index} has an invalid field set")
                path = item.get("path")
                if not isinstance(path, str) or path in receipt_index:
                    raise ValueError(f"Receipt record {index} has a missing or duplicate path")
                receipt_index[path] = item
            for index, item in enumerate(catalog_records):
                if not isinstance(item, dict) or not isinstance(item.get("path"), str) or item["path"] in catalog_index:
                    raise ValueError(f"Catalog record {index} has a missing or duplicate path")
                catalog_index[item["path"]] = item
            manifest_paths = {row["path"] for row in manifest_records}
            if set(receipt_index) != manifest_paths or set(catalog_index) != manifest_paths:
                raise ValueError("Catalog, receipt and manifest paths do not match exactly")
            for row in manifest_records:
                path = row["path"]
                receipt_row = receipt_index[path]
                catalog_row = catalog_index[path]
                expected = {
                    "source": row["source"],
                    "declared_license": row["license"],
                }
                if any(receipt_row.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Receipt provenance mismatch for {path}")
                if catalog_row.get("source") != row["source"] or catalog_row.get("license") != row["license"]:
                    raise ValueError(f"Catalog provenance mismatch for {path}")
                if (receipt_row.get("review_status") != "approved"
                        or not isinstance(receipt_row.get("rights_evidence"), str)
                        or len(receipt_row["rights_evidence"].strip()) < 12
                        or not isinstance(receipt_row.get("reviewed_by"), str)
                        or len(receipt_row["reviewed_by"].strip()) < 2):
                    raise ValueError(f"Per-document human rights-review evidence is incomplete for {path}")
                document = _resolve_inside(manifest_file.parent, path, f"Document path {path}")
                if receipt_row.get("content_sha256") != _sha256_file(document):
                    raise ValueError(f"Document SHA-256 mismatch for {path}")
                if catalog_row.get("review_status") != "approved" or catalog_row.get("reviewed_by") != receipt_row.get("reviewed_by"):
                    raise ValueError(f"Catalog approval metadata mismatch for {path}")
            _add(checks, "schema_v2_receipt_and_hash_chain", "pass", "Catalog, manifest and every document match the schema-v2 receipt")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _add(checks, "schema_v2_receipt_and_hash_chain", "blocked", str(exc))

    approval: dict[str, Any] | None = None
    if approval_file.is_file() and manifest_hash and receipt_hash:
        try:
            approval = _read_json(approval_file, "Final approval record")
            required = {
                "schema_version", "status", "manifest_sha256", "receipt_sha256",
                "reviewer", "reason", "rights_review_confirmed", "quality_review_confirmed",
                "reviewed_utc",
            }
            if set(approval) != required or type(approval.get("schema_version")) is not int or approval.get("schema_version") != APPROVAL_SCHEMA_VERSION:
                raise ValueError("Final approval record schema is invalid")
            if approval.get("status") != "approved":
                raise ValueError("Final approval record is not approved")
            if approval.get("manifest_sha256") != manifest_hash or approval.get("receipt_sha256") != receipt_hash:
                raise ValueError("Final approval record is stale: manifest or receipt hash changed")
            if not isinstance(approval.get("reviewer"), str) or len(approval["reviewer"].strip()) < 2:
                raise ValueError("Final approval reviewer is missing")
            if not isinstance(approval.get("reason"), str) or len(approval["reason"].strip()) < 12:
                raise ValueError("Final approval reason is too short")
            if approval.get("rights_review_confirmed") is not True or approval.get("quality_review_confirmed") is not True:
                raise ValueError("Both rights and quality review confirmations are required")
            datetime.fromisoformat(approval["reviewed_utc"])
            _add(checks, "final_human_approval", "pass", f"Approved by {approval['reviewer']}; record is bound to current manifest and receipt")
        except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
            _add(checks, "final_human_approval", "blocked", str(exc))
    else:
        _add(checks, "final_human_approval", "review", "A separate, explicit human final-approval record has not been supplied")

    blocked = [item for item in checks if item["status"] == "blocked"]
    review = [item for item in checks if item["status"] == "review"]
    status = "blocked" if blocked else ("ready_for_human_approval" if review else "approved_for_short_baseline_consideration")
    return {
        "schema_version": 1,
        "project": "GENESIS AI",
        "stage": "M5.1.4 Final Corpus Approval",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "training_started": False,
        "training_authorized": False,
        "manifest_path": str(manifest_file),
        "manifest_sha256": manifest_hash,
        "receipt_path": str(receipt_file),
        "receipt_sha256": receipt_hash,
        "approval_path": str(approval_file),
        "split_counts": split_counts,
        "checks": checks,
        "blocked_checks": len(blocked),
        "review_checks": len(review),
        "limitations": [
            "SHA-256 proves byte consistency, not source authenticity, copyright ownership or legal permission.",
            "Human reviewer identity and declarations are not cryptographically authenticated.",
            "A passing approval gate does not bypass M5 readiness, hardware preflight or M5.1.5 execution controls.",
            "This module never starts training and never modifies model weights.",
        ],
    }


def create_final_approval_record(
    manifest_path: str | Path,
    *,
    reviewer: str,
    reason: str,
    rights_review_confirmed: bool,
    quality_review_confirmed: bool,
    receipt_path: str | Path | None = None,
    approval_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write a hash-bound human approval record after all technical checks pass."""
    if not isinstance(reviewer, str) or len(reviewer.strip()) < 2:
        raise ValueError("reviewer must contain at least two characters")
    if not isinstance(reason, str) or len(reason.strip()) < 12:
        raise ValueError("reason must contain at least twelve characters")
    if rights_review_confirmed is not True or quality_review_confirmed is not True:
        raise ValueError("Both explicit rights and quality review confirmations are required")
    report = audit_final_corpus_approval(manifest_path, receipt_path=receipt_path, approval_path=approval_path)
    technical_blockers = [row for row in report["checks"] if row["status"] == "blocked"]
    if technical_blockers:
        raise ValueError("Cannot approve corpus while technical checks are blocked: " + "; ".join(row["detail"] for row in technical_blockers))
    manifest_file = Path(manifest_path).resolve()
    receipt_file = Path(receipt_path).resolve() if receipt_path else manifest_file.parent / "dataset_intake_receipt.json"
    approval_file = Path(approval_path).resolve() if approval_path else manifest_file.parent / "final_corpus_approval.json"
    payload = {
        "schema_version": APPROVAL_SCHEMA_VERSION,
        "status": "approved",
        "manifest_sha256": _sha256_file(manifest_file),
        "receipt_sha256": _sha256_file(receipt_file),
        "reviewer": reviewer.strip(),
        "reason": reason.strip(),
        "rights_review_confirmed": True,
        "quality_review_confirmed": True,
        "reviewed_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(approval_file, payload)
    return {"status": "approval_record_created", "approval_path": str(approval_file),
            "manifest_sha256": payload["manifest_sha256"], "receipt_sha256": payload["receipt_sha256"],
            "training_started": False, "training_authorized": False}


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="Audit manifest, receipt and optional final approval")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--receipt")
    audit.add_argument("--approval")
    audit.add_argument("--output")
    approve = sub.add_parser("approve", help="Create a separate hash-bound human approval record")
    approve.add_argument("--manifest", required=True)
    approve.add_argument("--receipt")
    approve.add_argument("--approval")
    approve.add_argument("--reviewer", required=True)
    approve.add_argument("--reason", required=True)
    approve.add_argument("--rights-review-confirmed", action="store_true")
    approve.add_argument("--quality-review-confirmed", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            report = audit_final_corpus_approval(args.manifest, receipt_path=args.receipt, approval_path=args.approval)
            if args.output:
                _atomic_json(Path(args.output).resolve(), report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["status"] == "approved_for_short_baseline_consideration" else 2
        result = create_final_approval_record(
            args.manifest, receipt_path=args.receipt, approval_path=args.approval,
            reviewer=args.reviewer, reason=args.reason,
            rights_review_confirmed=args.rights_review_confirmed,
            quality_review_confirmed=args.quality_review_confirmed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "error": f"{type(exc).__name__}: {exc}",
                          "training_started": False, "training_authorized": False}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
