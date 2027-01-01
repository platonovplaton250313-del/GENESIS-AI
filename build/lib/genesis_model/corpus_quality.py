"""Deterministic, read-only quality report for a GENESIS dataset manifest."""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from .dataset import load_dataset_manifest


def build_corpus_quality_report(manifest_path: str | Path) -> dict[str, Any]:
    """Summarize corpus coverage and flag review items without altering data.

    A declared license label is recorded, not legally verified. This report is
    a curation aid and must not be treated as proof of usage rights.
    """
    manifest = load_dataset_manifest(manifest_path)
    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for record in manifest.records:
        by_split[record["split"]].append(record)

    warnings: list[dict[str, str]] = []
    split_summary: dict[str, dict[str, Any]] = {}
    all_lengths: list[int] = []
    language_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()

    for split, records in by_split.items():
        lengths = [int(record["characters"]) for record in records]
        all_lengths.extend(lengths)
        for record in records:
            language_counts[str(record["language"])] += 1
            license_counts[str(record["license"])] += 1
            if int(record["characters"]) < 80:
                warnings.append({
                    "code": "short_document",
                    "split": split,
                    "path": str(record["path"]),
                    "message": "Документ короче 80 символов; проверьте его полезность.",
                })
        split_summary[split] = {
            "documents": len(records),
            "characters": sum(lengths),
            "utf8_bytes": sum(int(record["utf8_bytes"]) for record in records),
            "min_document_characters": min(lengths) if lengths else 0,
            "median_document_characters": median(lengths) if lengths else 0,
            "max_document_characters": max(lengths) if lengths else 0,
        }

    train_count = len(by_split["train"])
    for split in ("validation", "test"):
        count = len(by_split[split])
        if train_count and count / train_count < 0.05:
            warnings.append({
                "code": "small_holdout_split",
                "split": split,
                "path": "",
                "message": "Holdout split содержит менее 5% числа train-документов; оценка может быть нестабильной.",
            })

    return {
        "schema_version": 1,
        "manifest": Path(manifest_path).name,
        "documents_total": len(manifest.records),
        "characters_total": sum(all_lengths),
        "document_character_length": {
            "min": min(all_lengths) if all_lengths else 0,
            "median": median(all_lengths) if all_lengths else 0,
            "max": max(all_lengths) if all_lengths else 0,
        },
        "splits": split_summary,
        "languages": dict(sorted(language_counts.items())),
        "declared_licenses": dict(sorted(license_counts.items())),
        "license_verification": "not_performed",
        "warnings": warnings,
    }


def write_report(report: dict[str, Any], output_path: str | Path) -> None:
    """Atomically write a JSON report without overwriting source data."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
