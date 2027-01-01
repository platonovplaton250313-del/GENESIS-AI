"""Validated dataset-manifest loading with split and provenance checks."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from dataclasses import dataclass
from pathlib import Path

from .preprocessing import preprocess_text


_ALLOWED_SPLITS = {"train", "validation", "test"}
_REQUIRED_RECORD_FIELDS = {"path", "source", "license", "language", "split",
                           "collected_on", "preprocessing"}


@dataclass(frozen=True)
class DatasetManifest:
    train_texts: tuple[str, ...]
    validation_texts: tuple[str, ...]
    test_texts: tuple[str, ...]
    records: tuple[dict, ...]


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    """Load UTF-8 documents and ensure metadata, paths and split separation are valid.

    All paths are relative to the manifest file. Duplicate file content across
    splits is rejected to reduce accidental train/validation/test contamination.
    """
    manifest_path = Path(path).resolve()
    root = manifest_path.parent
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read dataset manifest: {exc}") from exc

    if (not isinstance(payload, dict) or set(payload) != {"version", "datasets"}
            or type(payload.get("version")) is not int or payload.get("version") != 1
            or not isinstance(payload.get("datasets"), list)
            or not payload["datasets"]):
        raise ValueError("Manifest must contain version=1 and a non-empty datasets list")

    texts: dict[str, list[str]] = {split: [] for split in _ALLOWED_SPLITS}
    records: list[dict] = []
    seen_paths: set[Path] = set()
    seen_hashes: dict[str, str] = {}

    for index, entry in enumerate(payload["datasets"]):
        if not isinstance(entry, dict) or set(entry) != _REQUIRED_RECORD_FIELDS:
            raise ValueError(f"Dataset entry {index} must contain exactly: "
                             f"{', '.join(sorted(_REQUIRED_RECORD_FIELDS))}")
        values = {key: entry[key] for key in _REQUIRED_RECORD_FIELDS}
        if any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ValueError(f"Dataset entry {index} contains an empty or invalid field")
        relative_name = values["path"]
        if "\\" in relative_name:
            raise ValueError(f"Dataset entry {index} path must use forward slashes")
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts or "." in relative_path.parts:
            raise ValueError(f"Dataset entry {index} path must stay inside the manifest directory")
        try:
            parsed_date = date.fromisoformat(values["collected_on"])
            if parsed_date.isoformat() != values["collected_on"]:
                raise ValueError("date must use canonical YYYY-MM-DD format")
        except ValueError as exc:
            raise ValueError(f"Dataset entry {index} collected_on must be YYYY-MM-DD") from exc
        split = values["split"]
        if split not in _ALLOWED_SPLITS:
            raise ValueError(f"Dataset entry {index} has unsupported split: {split}")

        resolved = (root / relative_path).resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"Dataset entry {index} points outside the manifest folder or is missing")
        if resolved in seen_paths:
            raise ValueError(f"Duplicate dataset path: {relative_name}")
        seen_paths.add(resolved)
        try:
            raw = resolved.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"Dataset file {relative_name} must be readable UTF-8 text") from exc
        if not text.strip():
            raise ValueError(f"Dataset file {relative_name} is empty")

        cleaned_text = preprocess_text(text)
        if not cleaned_text:
            raise ValueError(f"Dataset file {relative_name} is empty after preprocessing")
        digest = hashlib.sha256(raw).hexdigest()
        normalized_digest = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
        previous_split = seen_hashes.get(normalized_digest)
        if previous_split is not None:
            raise ValueError("Identical normalized document content appears more than once; "
                             f"first split={previous_split}, duplicate split={split}")
        seen_hashes[normalized_digest] = split
        texts[split].append(cleaned_text)
        records.append({
            "path": relative_path.as_posix(),
            "source": values["source"],
            "license": values["license"],
            "language": values["language"],
            "split": split,
            "collected_on": values["collected_on"],
            "preprocessing": values["preprocessing"],
            "sha256": digest,
            "normalized_sha256": normalized_digest,
            "characters": len(cleaned_text),
            "utf8_bytes": len(raw),
        })

    missing_splits = _ALLOWED_SPLITS - {name for name, documents in texts.items() if documents}
    if missing_splits:
        raise ValueError("Manifest must contain documents for every split: "
                         + ", ".join(sorted(missing_splits)))
    return DatasetManifest(tuple(texts["train"]), tuple(texts["validation"]),
                           tuple(texts["test"]), tuple(records))
