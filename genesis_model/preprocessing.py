"""Versioned, deterministic text normalization for GENESIS datasets."""
from __future__ import annotations

import re
import unicodedata


PREPROCESSING_VERSION = "nfc_lf_trim_trailing_blank_lines_v1"


def preprocess_text(text: str) -> str:
    """Normalize Unicode and line endings while preserving meaningful spacing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
