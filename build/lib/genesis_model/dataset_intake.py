"""Strict intake for user-reviewed GENESIS text corpora.

The intake tool never downloads data, assigns licenses, chooses splits, or claims
that a license has been legally verified. It converts a reviewed catalog into
the existing v1 manifest only after explicit provenance/rights review fields
are supplied for every document.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

from .dataset import load_dataset_manifest
from .corpus_quality import build_corpus_quality_report
from .corpus_integrity import build_corpus_integrity_report

CATALOG_FIELDS = {
    "path", "source", "license", "language", "split", "collected_on",
    "preprocessing", "rights_evidence", "review_status", "reviewed_by",
}
MANIFEST_FIELDS = {
    "path", "source", "license", "language", "split", "collected_on",
    "preprocessing",
}
SPLITS = {"train", "validation", "test"}
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def build_manifest_from_catalog(catalog_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    catalog_file = Path(catalog_path).resolve()
    output_file = Path(output_path).resolve()
    try:
        catalog = json.loads(catalog_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read intake catalog: {exc}") from exc
    if not isinstance(catalog, dict) or set(catalog) != {"version", "records"} or catalog["version"] != 1 or not isinstance(catalog["records"], list) or not catalog["records"]:
        raise ValueError("Catalog must contain version=1 and a non-empty records list")

    records: list[dict[str, str]] = []
    seen_paths: set[Path] = set()
    seen_hashes: dict[str, str] = {}
    split_counts = {split: 0 for split in SPLITS}
    review_count = 0
    rights_receipts: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    for index, item in enumerate(catalog["records"]):
        if not isinstance(item, dict) or set(item) != CATALOG_FIELDS:
            raise ValueError(f"Catalog record {index} must contain exactly: {', '.join(sorted(CATALOG_FIELDS))}")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in CATALOG_FIELDS):
            raise ValueError(f"Catalog record {index} contains an empty/non-text field")
        if item["review_status"] != "approved":
            raise ValueError(f"Catalog record {index} has not been explicitly approved for review")
        if len(item["rights_evidence"].strip()) < 12:
            raise ValueError(f"Catalog record {index} needs a meaningful rights_evidence note")
        if len(item["reviewed_by"].strip()) < 2:
            raise ValueError(f"Catalog record {index} needs a reviewer identifier/name")
        if item["split"] not in SPLITS:
            raise ValueError(f"Catalog record {index} has invalid split")
        try:
            parsed = date.fromisoformat(item["collected_on"])
            if parsed.isoformat() != item["collected_on"]:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Catalog record {index} collected_on must use YYYY-MM-DD") from exc

        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or "." in relative.parts or "\\" in item["path"]:
            raise ValueError(f"Catalog record {index} path must be a safe relative path")
        resolved = (catalog_file.parent / relative).resolve()
        if not resolved.is_relative_to(catalog_file.parent) or not resolved.is_file():
            raise ValueError(f"Catalog record {index} file is missing or escapes catalog directory")
        if resolved.suffix.lower() not in {".txt", ".md"}:
            raise ValueError(f"Catalog record {index} must point to .txt or .md UTF-8 text")
        if resolved.stat().st_size > MAX_DOCUMENT_BYTES:
            raise ValueError(f"Catalog record {index} exceeds 20 MiB")
        if resolved in seen_paths:
            raise ValueError(f"Duplicate path: {item['path']}")
        seen_paths.add(resolved)
        raw = resolved.read_bytes()
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Catalog record {index} is not valid UTF-8") from exc
        if not content.strip() or "\x00" in content:
            raise ValueError(f"Catalog record {index} is empty or contains NUL")
        digest = hashlib.sha256(" ".join(content.casefold().split()).encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate normalized content in {item['path']} and {seen_hashes[digest]}")
        seen_hashes[digest] = item["path"]
        split_counts[item["split"]] += 1
        review_count += 1
        rights_receipts.append({
            "path": item["path"], "source": item["source"], "declared_license": item["license"],
            "rights_evidence": item["rights_evidence"], "review_status": item["review_status"],
            "reviewed_by": item["reviewed_by"], "content_sha256": hashlib.sha256(raw).hexdigest(),
        })
        if len(content.strip()) < 80:
            warnings.append({"code": "short_document", "path": item["path"], "message": "Документ короче 80 символов; требуется ручная проверка."})
        records.append({key: item[key] for key in MANIFEST_FIELDS})

    missing = sorted(split for split, count in split_counts.items() if count == 0)
    if missing:
        raise ValueError("Catalog must explicitly contain all three splits; missing: " + ", ".join(missing))

    manifest_payload = {"version": 1, "datasets": records}
    _atomic_json(output_file, manifest_payload)
    # Validate the emitted manifest with the exact production loader.
    loaded = load_dataset_manifest(output_file)
    receipt_path = output_file.parent / "dataset_intake_receipt.json"
    catalog_digest = hashlib.sha256(catalog_file.read_bytes()).hexdigest()
    _atomic_json(receipt_path, {
        "schema_version": 1, "catalog_sha256": catalog_digest,
        "manifest": output_file.name, "records": rights_receipts,
        "rights_review": "submitter-declared review evidence; not independently or legally verified",
    })
    return {
        "status": "created_and_validated",
        "manifest": str(output_file),
        "documents": len(loaded.records),
        "split_counts": split_counts,
        "reviewed_records": review_count,
        "receipt": str(receipt_path.resolve()),
        "rights_review": "catalog records marked approved by submitter; not independently or legally verified",
        "warnings": warnings,
    }


def audit_manifest(manifest_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    manifest = load_dataset_manifest(manifest_path)
    quality = build_corpus_quality_report(manifest_path)
    integrity = build_corpus_integrity_report(manifest_path)
    report = {
        "schema_version": 1,
        "status": "review_required" if quality["warnings"] or integrity["warnings"] else "structurally_valid_review_still_required",
        "manifest": str(Path(manifest_path).resolve()),
        "documents": len(manifest.records),
        "split_counts": {name: len(getattr(manifest, f"{name}_texts")) for name in ("train", "validation", "test")},
        "quality": quality,
        "integrity": integrity,
        "license_verification": "not_performed",
        "source_authenticity_verification": "not_performed",
    }
    destination = Path(output_dir) / "dataset_intake_audit.json"
    _atomic_json(destination, report)
    report["report_path"] = str(destination.resolve())
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and audit reviewed GENESIS dataset manifests")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--catalog", required=True)
    build.add_argument("--output", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            result = build_manifest_from_catalog(args.catalog, args.output)
        else:
            result = audit_manifest(args.manifest, args.output_dir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
