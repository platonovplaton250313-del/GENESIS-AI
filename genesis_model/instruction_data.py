"""Strict JSONL instruction-dataset loading and response-only target encoding.

The format is intentionally small and auditable. It is for supervised fine-tuning
(SFT) experiments, not a claim that the resulting model is instruction-capable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .preprocessing import preprocess_text

MAX_RECORD_BYTES = 256 * 1024
MAX_MESSAGES_PER_EXAMPLE = 64
MAX_CONTENT_CHARACTERS = 20_000
MAX_EXAMPLES = 1_000_000
IGNORE_INDEX = -100
_ALLOWED_ROLES = {"system", "user", "assistant"}


@dataclass(frozen=True)
class InstructionMessage:
    role: str
    content: str


@dataclass(frozen=True)
class InstructionExample:
    example_id: str
    messages: tuple[InstructionMessage, ...]


@dataclass(frozen=True)
class InstructionDataset:
    path: str
    sha256: str
    examples: tuple[InstructionExample, ...]

    @property
    def example_count(self) -> int:
        return len(self.examples)


@dataclass(frozen=True)
class InstructionSplits:
    train: InstructionDataset
    validation: InstructionDataset
    test: InstructionDataset | None = None


@dataclass(frozen=True)
class EncodedInstructionExample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    supervised_tokens: int


def _validate_record(value: Any, line_number: int) -> InstructionExample:
    prefix = f"JSONL line {line_number}"
    if not isinstance(value, dict) or set(value) != {"id", "messages"}:
        raise ValueError(f"{prefix}: record must contain exactly 'id' and 'messages'")

    example_id = value["id"]
    if (not isinstance(example_id, str) or not example_id.strip()
            or len(example_id) > 128 or example_id != example_id.strip()):
        raise ValueError(f"{prefix}: id must be a trimmed non-empty string (max 128 chars)")

    raw_messages = value["messages"]
    if (not isinstance(raw_messages, list) or len(raw_messages) < 2
            or len(raw_messages) > MAX_MESSAGES_PER_EXAMPLE):
        raise ValueError(
            f"{prefix}: messages must contain 2..{MAX_MESSAGES_PER_EXAMPLE} items"
        )

    messages: list[InstructionMessage] = []
    for index, raw_message in enumerate(raw_messages):
        if not isinstance(raw_message, dict) or set(raw_message) != {"role", "content"}:
            raise ValueError(f"{prefix}: message {index} must contain exactly role and content")
        role = raw_message["role"]
        content = raw_message["content"]
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(f"{prefix}: message {index} has an unsupported role")
        if not isinstance(content, str) or len(content) > MAX_CONTENT_CHARACTERS:
            raise ValueError(f"{prefix}: message {index} content must be text <= {MAX_CONTENT_CHARACTERS} chars")
        normalized = preprocess_text(content)
        if not normalized.strip() or "\x00" in normalized:
            raise ValueError(f"{prefix}: message {index} content is empty or contains NUL")
        messages.append(InstructionMessage(role=role, content=normalized))

    roles = [message.role for message in messages]
    cursor = 0
    if roles and roles[0] == "system":
        cursor = 1
    if cursor >= len(roles):
        raise ValueError(f"{prefix}: a system message must be followed by a user/assistant turn")
    while cursor < len(roles):
        if roles[cursor] != "user":
            raise ValueError(f"{prefix}: expected user message at position {cursor}")
        cursor += 1
        if cursor >= len(roles) or roles[cursor] != "assistant":
            raise ValueError(f"{prefix}: every user message must be followed by assistant")
        cursor += 1
    if roles[-1] != "assistant":
        raise ValueError(f"{prefix}: conversation must end with an assistant response")

    return InstructionExample(example_id=example_id, messages=tuple(messages))


def load_instruction_jsonl(path: str | Path) -> InstructionDataset:
    """Load and validate one UTF-8 JSONL file; reject duplicate example IDs."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {source}")

    digest = hashlib.sha256()
    examples: list[InstructionExample] = []
    seen_ids: set[str] = set()
    with source.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            digest.update(raw_line)
            if len(raw_line) > MAX_RECORD_BYTES:
                raise ValueError(f"JSONL line {line_number}: record exceeds {MAX_RECORD_BYTES} bytes")
            if not raw_line.strip():
                continue
            try:
                decoded = raw_line.decode("utf-8", errors="strict")
                value = json.loads(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"JSONL line {line_number}: invalid UTF-8 JSON: {exc}") from exc
            example = _validate_record(value, line_number)
            if example.example_id in seen_ids:
                raise ValueError(f"JSONL line {line_number}: duplicate example id {example.example_id!r}")
            seen_ids.add(example.example_id)
            examples.append(example)
            if len(examples) > MAX_EXAMPLES:
                raise ValueError(f"Instruction dataset exceeds {MAX_EXAMPLES} examples")

    if not examples:
        raise ValueError("Instruction dataset is empty")
    return InstructionDataset(
        path=str(source.resolve()), sha256=digest.hexdigest(), examples=tuple(examples)
    )


def _example_content_fingerprint(example: InstructionExample) -> str:
    payload = [
        {"role": message.role, "content": message.content}
        for message in example.messages
    ]
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def load_instruction_splits(train_path: str | Path,
                             validation_path: str | Path,
                             test_path: str | Path | None = None) -> InstructionSplits:
    """Load SFT splits and reject duplicate IDs or exact conversations across splits."""
    train = load_instruction_jsonl(train_path)
    validation = load_instruction_jsonl(validation_path)
    test = load_instruction_jsonl(test_path) if test_path is not None else None
    datasets = [train, validation] + ([test] if test is not None else [])

    seen_ids: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    for dataset in datasets:
        split_name = "train" if dataset is train else "validation" if dataset is validation else "test"
        for example in dataset.examples:
            previous_split = seen_ids.get(example.example_id)
            if previous_split is not None:
                raise ValueError(
                    f"Instruction example id {example.example_id!r} appears in both "
                    f"{previous_split} and {split_name} splits"
                )
            seen_ids[example.example_id] = split_name
            fingerprint = _example_content_fingerprint(example)
            previous_split = seen_content.get(fingerprint)
            if previous_split is not None:
                raise ValueError(
                    f"Duplicate instruction conversation appears in both "
                    f"{previous_split} and {split_name} splits"
                )
            seen_content[fingerprint] = split_name

    return InstructionSplits(train=train, validation=validation, test=test)


def encode_instruction_example(example: InstructionExample, tokenizer: Any) -> EncodedInstructionExample:
    """Encode messages while applying loss only to assistant response tokens.

    Role headers and system/user content are context-only. Assistant content and
    a newline response terminator are supervised. BPE is applied independently
    per segment, so merge rules never cross role/content boundaries.
    """
    token_ids: list[int] = []
    trainable: list[bool] = []

    for index, message in enumerate(example.messages):
        if index:
            separator = tokenizer.encode("\n\n")
            token_ids.extend(separator)
            trainable.extend([False] * len(separator))

        header = tokenizer.encode(f"<|{message.role}|>\n")
        token_ids.extend(header)
        trainable.extend([False] * len(header))

        body = message.content + ("\n" if message.role == "assistant" else "")
        body_tokens = tokenizer.encode(body)
        token_ids.extend(body_tokens)
        trainable.extend([message.role == "assistant"] * len(body_tokens))

    if len(token_ids) < 2:
        raise ValueError(f"Instruction example {example.example_id!r} encodes to fewer than 2 tokens")

    # Labels align with token positions: logit at t predicts token t+1.
    # Position zero has no preceding logit and is always ignored.
    labels = [
        token_id if index > 0 and trainable[index] else IGNORE_INDEX
        for index, token_id in enumerate(token_ids)
    ]
    supervised = sum(label != IGNORE_INDEX for label in labels)
    if supervised < 1:
        raise ValueError(f"Instruction example {example.example_id!r} has no supervised assistant tokens")

    return EncodedInstructionExample(
        input_ids=tuple(token_ids), labels=tuple(labels), supervised_tokens=supervised
    )
