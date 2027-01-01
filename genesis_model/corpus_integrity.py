"""Read-only near-duplicate, split-leakage and boilerplate audit for GENESIS corpora.

The checks are deterministic heuristics. They do not establish semantic equivalence,
source authenticity, factual quality, or legal permission to use a document.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from .dataset import load_dataset_manifest

_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _tokens(text: str) -> list[str]:
    return [token for token in _WORD_RE.sub(" ", text.casefold()).split() if token]


def _shingles(tokens: list[str], size: int) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return set()
    return {tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1)}


def _normalized_paragraph(paragraph: str) -> str:
    return _SPACE_RE.sub(" ", paragraph.casefold()).strip()


def build_corpus_integrity_report(
    manifest_path: str | Path,
    *,
    shingle_size: int = 5,
    near_duplicate_threshold: float = 0.80,
    min_shingles: int = 8,
    max_document_pairs: int = 5000,
    max_findings: int = 200,
    boilerplate_min_words: int = 8,
    skew_threshold: float = 0.80,
) -> dict[str, Any]:
    """Build bounded deterministic findings without modifying corpus files."""
    if type(shingle_size) is not int or not 2 <= shingle_size <= 12:
        raise ValueError("shingle_size must be an integer from 2 to 12")
    if not 0.0 < near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    if type(min_shingles) is not int or min_shingles < 1:
        raise ValueError("min_shingles must be a positive integer")
    if type(max_document_pairs) is not int or max_document_pairs < 1:
        raise ValueError("max_document_pairs must be a positive integer")
    if type(max_findings) is not int or max_findings < 1:
        raise ValueError("max_findings must be a positive integer")
    if type(boilerplate_min_words) is not int or boilerplate_min_words < 1:
        raise ValueError("boilerplate_min_words must be a positive integer")
    if not 0.5 <= skew_threshold <= 1.0:
        raise ValueError("skew_threshold must be between 0.5 and 1.0")

    manifest_file = Path(manifest_path).resolve()
    manifest = load_dataset_manifest(manifest_file)
    documents: list[dict[str, Any]] = []
    for record in manifest.records:
        # The loader has already validated containment, existence and UTF-8 decoding.
        text = (manifest_file.parent / record["path"]).read_text(encoding="utf-8")
        tokens = _tokens(text)
        documents.append({
            "path": str(record["path"]),
            "split": str(record["split"]),
            "language": str(record["language"]),
            "license": str(record["license"]),
            "shingles": _shingles(tokens, shingle_size),
            "paragraphs": {
                _normalized_paragraph(part)
                for part in re.split(r"\n\s*\n", text)
                if len(_tokens(part)) >= boilerplate_min_words
            },
        })

    pair_total = len(documents) * (len(documents) - 1) // 2
    pairs_checked = min(pair_total, max_document_pairs)
    near_duplicates: list[dict[str, Any]] = []
    split_leaks: list[dict[str, Any]] = []
    compared = 0
    for left_index, right_index in combinations(range(len(documents)), 2):
        if compared >= max_document_pairs:
            break
        compared += 1
        left, right = documents[left_index], documents[right_index]
        left_set, right_set = left["shingles"], right["shingles"]
        if len(left_set) < min_shingles or len(right_set) < min_shingles:
            continue
        union = left_set | right_set
        similarity = len(left_set & right_set) / len(union) if union else 0.0
        if similarity >= near_duplicate_threshold:
            finding = {
                "path_a": left["path"], "split_a": left["split"],
                "path_b": right["path"], "split_b": right["split"],
                "shingle_jaccard": round(similarity, 6),
            }
            if left["split"] != right["split"]:
                split_leaks.append(finding)
            else:
                near_duplicates.append(finding)

    paragraph_locations: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for document in documents:
        for paragraph in document["paragraphs"]:
            paragraph_locations[paragraph].append((document["path"], document["split"]))

    boilerplate: list[dict[str, Any]] = []
    boilerplate_cross_split: list[dict[str, Any]] = []
    for paragraph, locations in sorted(paragraph_locations.items()):
        if len(locations) < 2:
            continue
        split_names = sorted({split for _, split in locations})
        finding = {
            "fragment_sha256": hashlib.sha256(paragraph.encode("utf-8")).hexdigest(),
            "word_count": len(_tokens(paragraph)),
            "document_count": len(locations),
            "splits": split_names,
            "paths": sorted(path for path, _ in locations)[:20],
        }
        boilerplate.append(finding)
        if len(split_names) > 1:
            boilerplate_cross_split.append(finding)

    warnings: list[dict[str, str]] = []
    if pair_total > max_document_pairs:
        warnings.append({
            "code": "pair_scan_truncated",
            "message": f"Проверено {pairs_checked} из {pair_total} пар документов; полный перебор ограничен.",
        })
    if split_leaks:
        warnings.append({
            "code": "cross_split_near_duplicate",
            "message": "Найдены похожие фрагменты документов между разными split; проверьте утечку данных.",
        })
    if boilerplate_cross_split:
        warnings.append({
            "code": "cross_split_boilerplate",
            "message": "Одинаковые абзацы встречаются в нескольких split; оцените влияние шаблонного текста.",
        })

    for field, code, title in (
        ("language", "language_distribution_skew", "языков"),
        ("license", "declared_license_distribution_skew", "заявленных меток лицензий"),
    ):
        counts: dict[str, int] = defaultdict(int)
        for document in documents:
            counts[document[field]] += 1
        if counts:
            dominant, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
            share = count / len(documents)
            if share >= skew_threshold and len(counts) > 1:
                warnings.append({
                    "code": code,
                    "message": f"Категория «{dominant}» составляет {share:.1%} корпуса; проверьте баланс {title}.",
                })

    return {
        "schema_version": 1,
        "manifest": manifest_file.name,
        "documents_total": len(documents),
        "method": {
            "name": "word_shingle_jaccard",
            "shingle_size": shingle_size,
            "near_duplicate_threshold": near_duplicate_threshold,
            "minimum_shingles_per_document": min_shingles,
            "max_document_pairs": max_document_pairs,
            "document_pairs_total": pair_total,
            "document_pairs_checked": compared,
            "boilerplate_min_words": boilerplate_min_words,
            "skew_threshold": skew_threshold,
        },
        "near_duplicates_same_split": near_duplicates[:max_findings],
        "near_duplicates_cross_split": split_leaks[:max_findings],
        "repeated_paragraphs": boilerplate[:max_findings],
        "repeated_paragraphs_cross_split": boilerplate_cross_split[:max_findings],
        "findings_truncated": any(len(items) > max_findings for items in
                                   (near_duplicates, split_leaks, boilerplate, boilerplate_cross_split)),
        "warnings": warnings,
        "interpretation_limits": [
            "Shingle Jaccard is a lexical heuristic, not semantic similarity.",
            "A flagged overlap requires human review; it is not proof of leakage or plagiarism.",
            "Language and license values are declared metadata and are not independently verified.",
            "This audit does not verify legal rights, factual accuracy, or dataset safety.",
        ],
    }
