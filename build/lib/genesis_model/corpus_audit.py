"""Integrated, read-only corpus quality and split-isolation audit for GENESIS AI.

This tool reports deterministic lexical heuristics. It does not authenticate sources,
verify legal rights, establish semantic equivalence, or rewrite the corpus.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .corpus_integrity import build_corpus_integrity_report
from .corpus_quality import build_corpus_quality_report


def audit_corpus(
    manifest_path: str | Path,
    *,
    near_duplicate_threshold: float = 0.80,
    max_document_pairs: int = 5000,
) -> dict[str, Any]:
    """Combine quality and integrity reports into an explicit training gate."""
    quality = build_corpus_quality_report(manifest_path)
    integrity = build_corpus_integrity_report(
        manifest_path,
        near_duplicate_threshold=near_duplicate_threshold,
        max_document_pairs=max_document_pairs,
    )

    split_leaks = integrity.get("near_duplicates_cross_split", [])
    boilerplate_leaks = integrity.get("repeated_paragraphs_cross_split", [])
    truncated = bool(integrity.get("findings_truncated")) or any(
        warning.get("code") == "pair_scan_truncated"
        for warning in integrity.get("warnings", [])
    )
    quality_warnings = quality.get("warnings", [])
    integrity_warnings = integrity.get("warnings", [])

    blocking_reasons: list[str] = []
    review_reasons: list[str] = []
    if split_leaks:
        blocking_reasons.append("near-duplicate documents detected across dataset splits")
    if boilerplate_leaks:
        blocking_reasons.append("repeated paragraphs detected across dataset splits")
    if truncated:
        blocking_reasons.append("integrity scan was truncated; split isolation is not fully checked")
    if quality_warnings:
        review_reasons.append("corpus quality warnings require human review")
    non_blocking_integrity = [
        item for item in integrity_warnings
        if item.get("code") not in {
            "cross_split_near_duplicate", "cross_split_boilerplate", "pair_scan_truncated"
        }
    ]
    if non_blocking_integrity:
        review_reasons.append("corpus distribution or integrity warnings require human review")

    status = "blocked" if blocking_reasons else ("review_required" if review_reasons else "pass")
    return {
        "schema_version": 1,
        "status": status,
        "training_started": False,
        "manifest_path": str(Path(manifest_path).resolve()),
        "documents_total": quality["documents_total"],
        "split_summary": quality["splits"],
        "language_distribution": quality["languages"],
        "declared_license_distribution": quality["declared_licenses"],
        "quality_report": quality,
        "integrity_report": integrity,
        "blocking_reasons": blocking_reasons,
        "review_reasons": review_reasons,
        "limitations": [
            "Language and license distributions are based on declared metadata.",
            "Near-duplicate detection is lexical and cannot prove semantic identity.",
            "A clean report does not verify source authenticity, factual quality, safety, or legal rights.",
            "No corpus files are modified by this audit.",
        ],
    }


def write_json_atomic(path: str | Path, report: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Reviewed dataset manifest")
    parser.add_argument("--output", required=True, help="JSON report destination")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.80)
    parser.add_argument("--max-document-pairs", type=int, default=5000)
    args = parser.parse_args(argv)
    report = audit_corpus(
        args.manifest,
        near_duplicate_threshold=args.near_duplicate_threshold,
        max_document_pairs=args.max_document_pairs,
    )
    write_json_atomic(args.output, report)
    print(json.dumps({
        "status": report["status"],
        "documents_total": report["documents_total"],
        "blocking_reasons": report["blocking_reasons"],
        "review_reasons": report["review_reasons"],
        "output": str(Path(args.output).resolve()),
        "training_started": False,
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
