"""Conservative, provenance-preserving gate for bounded instruction-data samples.

This module does not fetch data, decide legal rights, or authorize model training.
It only converts already-reviewed canonical records when explicit source and
row-level attestations are supplied by an accountable reviewer.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")
_ALLOWED_LICENSES = {"Apache-2.0", "CC-BY-4.0"}


@dataclass(frozen=True)
class SourceAttestation:
    repo_id: str
    revision: str
    license_id: str
    dataset_card_sha256: str
    license_file_sha256: str
    attribution: str
    rights_review_confirmed: bool = False
    terms_review_confirmed: bool = False
    reviewer: str = ""

    def validate(self) -> None:
        if not self.repo_id or "/" not in self.repo_id:
            raise ValueError("repo_id must be an owner/name identifier")
        if not _REVISION.fullmatch(self.revision):
            raise ValueError("revision must be a pinned 40-character commit hash")
        if self.license_id not in _ALLOWED_LICENSES:
            raise ValueError("license is not in the conservative allowlist")
        if not _SHA256.fullmatch(self.dataset_card_sha256):
            raise ValueError("dataset_card_sha256 must be a lowercase SHA-256")
        if not _SHA256.fullmatch(self.license_file_sha256):
            raise ValueError("license_file_sha256 must be a lowercase SHA-256")
        if not self.attribution.strip() or not self.reviewer.strip():
            raise ValueError("attribution and reviewer are required")
        if not self.rights_review_confirmed or not self.terms_review_confirmed:
            raise ValueError("rights and terms review must be explicitly confirmed")


def verify_source_evidence(source: SourceAttestation, dataset_card_path: str | Path,
                           license_file_path: str | Path) -> dict[str, str]:
    """Verify local card/licence bytes against the hashes in the attestation."""
    source.validate()
    card_hash = hashlib.sha256(Path(dataset_card_path).read_bytes()).hexdigest()
    license_hash = hashlib.sha256(Path(license_file_path).read_bytes()).hexdigest()
    if card_hash != source.dataset_card_sha256:
        raise ValueError("dataset card hash does not match the source attestation")
    if license_hash != source.license_file_sha256:
        raise ValueError("licence file hash does not match the source attestation")
    return {"dataset_card_sha256": card_hash, "license_file_sha256": license_hash}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def _row_text_hash(prompt: str, answer: str) -> str:
    return hashlib.sha256((prompt + "\n" + answer).encode("utf-8")).hexdigest()


def _pii_flags(text: str) -> list[str]:
    flags = []
    if _EMAIL.search(text):
        flags.append("email_pattern")
    if _PHONE.search(text):
        flags.append("phone_pattern")
    return flags


def _eligible(row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if row.get("deleted") is True:
        reasons.append("deleted")
    if row.get("is_spam") is True or row.get("split") == "spam":
        reasons.append("spam")
    if row.get("unsafe") is True:
        reasons.append("unsafe_flag")
    if row.get("review_status") not in {"approved", "accepted"}:
        reasons.append("not_approved")
    prompt, answer = row.get("prompt"), row.get("answer")
    if not isinstance(prompt, str) or not prompt.strip():
        reasons.append("missing_prompt")
    if not isinstance(answer, str) or not answer.strip():
        reasons.append("missing_answer")
    if isinstance(prompt, str) and isinstance(answer, str):
        if _pii_flags(prompt + "\n" + answer):
            reasons.append("possible_pii_pattern")
    language = row.get("language")
    if not isinstance(language, str) or language.lower() not in {"ru", "en", "ru-ru", "en-us", "en-gb"}:
        reasons.append("unsupported_or_missing_language")
    if not isinstance(row.get("source_id"), (str, int)) or str(row.get("source_id")).strip() == "":
        reasons.append("missing_source_id")
    return not reasons, reasons


def _split_for(source_id: str, text_hash: str, seed: str) -> str:
    value = int(hashlib.sha256(f"{seed}:{source_id}:{text_hash}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < 0.90:
        return "train"
    if value < 0.95:
        return "validation"
    return "test"


def oasst1_to_candidate_rows(messages: Iterable[dict[str, Any]], *,
                            max_messages: int = 2000) -> list[dict[str, Any]]:
    """Convert OASST1 message-tree rows into conservative parent/assistant pairs.

    This is a schema adapter, not a full OASST1 safety classifier. Rows failing
    the public review/deletion/tree/rank/label metadata checks are excluded;
    separate PII-pattern and human review remain mandatory downstream.
    """
    if not 1 <= max_messages <= 2000:
        raise ValueError("max_messages must be between 1 and 2000")
    indexed: dict[str, dict[str, Any]] = {}
    materialized = []
    for item in messages:
        if len(materialized) >= max_messages:
            raise ValueError(f"message sample exceeds bounded limit of {max_messages}")
        materialized.append(item)
    for item in materialized:
        if isinstance(item, dict) and isinstance(item.get("message_id"), str):
            indexed[item["message_id"]] = item

    candidates: list[dict[str, Any]] = []
    risk_labels = {"spam", "pii", "not_appropriate", "hate_speech",
                   "sexual_content", "violence", "toxicity"}

    def labels_are_clear(item: dict[str, Any]) -> bool:
        labels = item.get("labels")
        if not isinstance(labels, dict):
            return False
        names, values = labels.get("name"), labels.get("value")
        if not isinstance(names, list) or not isinstance(values, list) or len(names) != len(values):
            return False
        observed = dict(zip(names, values))
        return all(isinstance(observed.get(name), (int, float)) and
                   observed[name] == 0 for name in risk_labels)

    def reviewed(item: dict[str, Any]) -> bool:
        return (item.get("review_result") is True and
                isinstance(item.get("review_count"), int) and item["review_count"] >= 2 and
                item.get("deleted") is False and item.get("synthetic") is not True and
                item.get("tree_state") == "ready_for_export" and labels_are_clear(item))

    for answer in materialized:
        if not isinstance(answer, dict) or answer.get("role") != "assistant":
            continue
        parent = indexed.get(answer.get("parent_id"))
        if not isinstance(parent, dict) or parent.get("role") != "prompter":
            continue
        if answer.get("rank") != 0 or not reviewed(parent) or not reviewed(answer):
            continue
        language = answer.get("lang")
        if language not in {"ru", "en"} or parent.get("lang") != language:
            continue
        if not isinstance(parent.get("text"), str) or not isinstance(answer.get("text"), str):
            continue
        candidates.append({
            "source_id": answer["message_id"],
            "language": language,
            "prompt": parent["text"],
            "answer": answer["text"],
            "review_status": "approved",
            "deleted": False,
            "is_spam": False,
            "unsafe": False,
            "source_message_id": answer["message_id"],
            "source_parent_id": parent["message_id"],
            "message_tree_id": answer.get("message_tree_id"),
        })
    return candidates


def audit_records(rows: Iterable[dict[str, Any]], source: SourceAttestation, *,
                  seed: str = "genesis-m5-1-37b-v1", max_rows: int = 1000,
                  near_duplicate_threshold: float = 0.96) -> dict[str, Any]:
    """Audit bounded canonical records; return accepted rows and rejection counts.

    Near-duplicate comparisons are intentionally bounded to max_rows. The input
    iterable is consumed once and raw rows are never copied into rejection logs.
    """
    source.validate()
    if not 1 <= max_rows <= 1000:
        raise ValueError("max_rows must be between 1 and 1000")
    if not 0.80 <= near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be between 0.80 and 1.0")

    accepted: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    exact_seen: set[str] = set()
    normalised_seen: list[str] = []
    total = 0
    for row in rows:
        total += 1
        if total > max_rows:
            raise ValueError(f"sample exceeds bounded limit of {max_rows} rows")
        if not isinstance(row, dict):
            rejected["invalid_record"] = rejected.get("invalid_record", 0) + 1
            continue
        ok, reasons = _eligible(row)
        if not ok:
            for reason in reasons:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue
        prompt, answer = row["prompt"].strip(), row["answer"].strip()
        text_hash = _row_text_hash(prompt, answer)
        if text_hash in exact_seen:
            rejected["exact_duplicate"] = rejected.get("exact_duplicate", 0) + 1
            continue
        normalised = _normalise(prompt + "\n" + answer)
        if any(SequenceMatcher(None, normalised, prior).ratio() >= near_duplicate_threshold
               for prior in normalised_seen):
            rejected["near_duplicate"] = rejected.get("near_duplicate", 0) + 1
            continue
        exact_seen.add(text_hash)
        normalised_seen.append(normalised)
        raw_hash = hashlib.sha256(_canonical_json(row)).hexdigest()
        accepted.append({
            "prompt": prompt,
            "answer": answer,
            "source": {
                "repo_id": source.repo_id,
                "revision": source.revision,
                "source_id": str(row["source_id"]),
                "language": row["language"].lower(),
                "license": source.license_id,
                "attribution": source.attribution,
                "raw_record_sha256": raw_hash,
                "text_sha256": text_hash,
                "source_parent_id": row.get("source_parent_id"),
                "message_tree_id": row.get("message_tree_id"),
            },
            "split": _split_for(str(row["source_id"]), text_hash, seed),
        })

    split_counts = {name: sum(item["split"] == name for item in accepted)
                    for name in ("train", "validation", "test")}
    return {
        "schema_version": 1,
        "source_attestation": asdict(source),
        "sample": {"rows_seen": total, "rows_accepted": len(accepted),
                   "rows_rejected": total - len(accepted), "rejection_reasons": rejected},
        "splits": split_counts,
        "accepted_records": accepted,
        "training_authorized": False,
        "training_authorization_reason": (
            "This audit is not legal approval, full-corpus approval, or a training authorization."
        ),
    }


def write_audit(result: dict[str, Any], output_path: str | Path) -> None:
    """Write a deterministic audit JSON without logging rejected source text."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
