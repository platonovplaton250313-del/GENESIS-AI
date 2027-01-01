"""Versioned character tokenizer and tokenizer loader for GENESIS experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class CharacterTokenizer:
    """Deterministic Unicode-character tokenizer with strict unknown handling."""

    FORMAT_VERSION = 1

    def __init__(self, vocabulary: Iterable[str]):
        tokens = list(vocabulary)
        if any(not isinstance(token, str) or len(token) != 1 for token in tokens):
            raise ValueError("Character vocabulary entries must each be one Unicode character")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Character vocabulary contains duplicates")
        if not tokens:
            raise ValueError("Character vocabulary must not be empty")
        self.vocabulary = tuple(tokens)
        self.stoi = {token: index for index, token in enumerate(self.vocabulary)}
        self.itos = {index: token for index, token in enumerate(self.vocabulary)}
        self.vocab_size = len(self.vocabulary)

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not isinstance(text, str) or not text:
            raise ValueError("Tokenizer training text must be a non-empty string")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError("Text contains characters outside tokenizer vocabulary: "
                             + repr(unknown[:8]))
        return [self.stoi[character] for character in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        output = []
        for token_id in token_ids:
            if type(token_id) is not int or token_id not in self.itos:
                raise ValueError("Token id is outside the vocabulary")
            output.append(self.itos[token_id])
        return "".join(output)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"type": "character", "format_version": self.FORMAT_VERSION,
                   "vocabulary": list(self.vocabulary), "vocab_size": self.vocab_size}
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or payload.get("type") != "character"
                or payload.get("format_version") != cls.FORMAT_VERSION
                or not isinstance(payload.get("vocabulary"), list)):
            raise ValueError("Unsupported character tokenizer format")
        tokenizer = cls(payload["vocabulary"])
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Character tokenizer vocabulary size mismatch")
        return tokenizer


def load_tokenizer(path: str | Path):
    """Load a supported GENESIS tokenizer from its explicit format marker."""
    from .bpe_tokenizer import ByteBPETokenizer

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read tokenizer file: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Tokenizer file must contain a JSON object")
    tokenizer_type = payload.get("type")
    if tokenizer_type == "character":
        return CharacterTokenizer.load(path)
    if tokenizer_type == "byte_bpe":
        return ByteBPETokenizer.load(path)
    raise ValueError("Unsupported tokenizer type")
