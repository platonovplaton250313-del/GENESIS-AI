"""Leakage-aware tokenizer and context diagnostics for GENESIS experiments."""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

import torch

from .bpe_tokenizer import ByteBPETokenizer
from .model import GenesisTransformer
from .tokenizer import CharacterTokenizer


def load_instruction_jsonl(path: str | Path) -> list[dict[str, str]]:
    """Load validated user/assistant pairs from a UTF-8 JSONL split."""
    records: list[dict[str, str]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")
        if isinstance(record.get("prompt"), str) and isinstance(record.get("expected"), str):
            user, assistant = record["prompt"], record["expected"]
        else:
            messages = record.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Missing messages list or prompt/expected pair at {path}:{line_number}")
            by_role = {message.get("role"): message.get("content")
                       for message in messages if isinstance(message, dict)}
            user, assistant = by_role.get("user"), by_role.get("assistant")
        if not isinstance(user, str) or not user or not isinstance(assistant, str) or not assistant:
            raise ValueError(f"Expected non-empty user/assistant messages at {path}:{line_number}")
        records.append({"prompt": user, "answer": assistant})
    if not records:
        raise ValueError(f"No instruction examples found in {path}")
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantiles(values: list[int]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": float(statistics.median(ordered)),
        "p90": ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 4),
    }


def _measure_tokenizer(tokenizer: Any, records: list[dict[str, str]],
                       contexts: tuple[int, ...], repeats: int = 3) -> dict[str, Any]:
    combined = [item["prompt"] + "\n" + item["answer"] for item in records]
    started = time.perf_counter()
    encoded_lengths: list[int | None] = []
    unknown_characters = 0
    total_characters = 0
    for _ in range(repeats):
        encoded_lengths = []
        for text in combined:
            total_characters += len(text)
            if isinstance(tokenizer, CharacterTokenizer):
                unknown = sum(character not in tokenizer.stoi for character in text)
                unknown_characters += unknown
                encoded_lengths.append(None if unknown else len(text))
            else:
                encoded_lengths.append(len(tokenizer.encode(text)))
    elapsed = max(time.perf_counter() - started, 1e-9)

    prompt_lengths: list[int | None] = []
    unknown_prompt_examples = 0
    for item in records:
        prompt = item["prompt"]
        if isinstance(tokenizer, CharacterTokenizer):
            unknown = sum(character not in tokenizer.stoi for character in prompt)
            if unknown:
                unknown_prompt_examples += 1
                prompt_lengths.append(None)
            else:
                prompt_lengths.append(len(prompt))
        else:
            prompt_lengths.append(len(tokenizer.encode(prompt)))

    valid_lengths = [length for length in encoded_lengths if length is not None]
    valid_prompt_lengths = [length for length in prompt_lengths if length is not None]
    total_tokens = sum(valid_lengths)
    encodable_examples = len(valid_lengths)
    return {
        "vocab_size": tokenizer.vocab_size,
        "examples": len(records),
        "encodable_examples": encodable_examples,
        "oov_examples": len(records) - encodable_examples,
        "oov_example_rate": round((len(records) - encodable_examples) / len(records), 6),
        "token_length": _quantiles(valid_lengths) if valid_lengths else None,
        "prompt_token_length": _quantiles(valid_prompt_lengths) if valid_prompt_lengths else None,
        "context_coverage": {
            str(context): round(sum(length is not None and length <= context
                                    for length in prompt_lengths) / len(prompt_lengths), 6)
            for context in contexts
        },
        "unknown_prompt_examples": unknown_prompt_examples,
        "unknown_character_count_per_pass": unknown_characters // repeats,
        "unknown_character_rate_per_pass": round(
            unknown_characters / max(total_characters, 1), 8
        ),
        "encode_examples_per_second": round(len(records) * repeats / elapsed, 3),
        "encode_tokens_per_second": round(total_tokens * repeats / elapsed, 3),
    }


def _model_parameter_count(vocab_size: int, d_model: int, block_size: int,
                           n_heads: int, n_layers: int) -> int:
    model = GenesisTransformer(vocab_size=vocab_size, block_size=block_size,
                               d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                               dropout=0.0)
    return sum(parameter.numel() for parameter in model.parameters())


def _matched_model_sizes(character_vocab: int, bpe_vocab: int, block_size: int,
                         n_heads: int = 4, n_layers: int = 1) -> dict[str, Any]:
    candidates = range(16, 129, 4)
    pairs = []
    for character_width in candidates:
        character_parameters = _model_parameter_count(
            character_vocab, character_width, block_size, n_heads, n_layers
        )
        for bpe_width in candidates:
            bpe_parameters = _model_parameter_count(
                bpe_vocab, bpe_width, block_size, n_heads, n_layers
            )
            difference = abs(character_parameters - bpe_parameters)
            relative = difference / max(character_parameters, bpe_parameters)
            pairs.append((relative, difference, character_width, bpe_width,
                          character_parameters, bpe_parameters))
    relative, difference, char_width, bpe_width, char_params, bpe_params = min(pairs)
    return {
        "block_size": block_size,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "character_d_model": char_width,
        "byte_bpe_d_model": bpe_width,
        "character_parameters": char_params,
        "byte_bpe_parameters": bpe_params,
        "absolute_parameter_difference": difference,
        "relative_parameter_difference": round(relative, 8),
        "within_5_percent": relative <= 0.05,
    }


def run_tokenizer_diagnostics(train_path: str | Path, validation_path: str | Path,
                              test_path: str | Path, fresh_eval_path: str | Path,
                              output_dir: str | Path, *, block_size: int = 64,
                              bpe_vocab_size: int = 384,
                              contexts: tuple[int, ...] = (64, 128, 256)) -> dict[str, Any]:
    """Compare tokenizers trained on train split only; validation/test are read-only."""
    paths = {name: Path(path).resolve() for name, path in {
        "train": train_path, "validation": validation_path,
        "test": test_path, "fresh_eval": fresh_eval_path,
    }.items()}
    if len(set(paths.values())) != len(paths):
        raise ValueError("Train, validation, test and fresh_eval must be separate files")

    splits = {name: load_instruction_jsonl(path) for name, path in paths.items()}
    train_texts = [item["prompt"] + "\n" + item["answer"] for item in splits["train"]]
    training_text = "\n".join(train_texts)
    character_tokenizer = CharacterTokenizer.from_text(training_text)
    bpe_tokenizer = ByteBPETokenizer.train(
        train_texts, vocab_size=bpe_vocab_size, min_frequency=2
    )

    results: dict[str, Any] = {}
    for tokenizer_name, tokenizer in (
        ("character", character_tokenizer), ("byte_bpe", bpe_tokenizer)
    ):
        results[tokenizer_name] = {
            split_name: _measure_tokenizer(tokenizer, records, contexts)
            for split_name, records in splits.items()
        }

    matched = _matched_model_sizes(character_tokenizer.vocab_size,
                                   bpe_tokenizer.vocab_size, block_size)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    character_path = output / "character_tokenizer_train_only.json"
    bpe_path = output / "byte_bpe_tokenizer_train_only.json"
    character_tokenizer.save(character_path)
    bpe_tokenizer.save(bpe_path)

    report = {
        "schema_version": 1,
        "experiment": "M5.1.36 tokenizer/context diagnostic",
        "training_policy": "Both tokenizers are fitted on train split only; validation/test/fresh_eval are encode-only.",
        "data": {
            name: {"path": str(path), "sha256": _sha256(path), "examples": len(splits[name])}
            for name, path in paths.items()
        },
        "tokenizers": results,
        "parameter_matched_models": matched,
        "tokenizer_artifacts": {
            "character": {"path": character_path.name, "sha256": _sha256(character_path)},
            "byte_bpe": {"path": bpe_path.name, "sha256": _sha256(bpe_path)},
        },
        "training_performed": False,
        "weights_changed": False,
        "checkpoint_created": False,
        "limitations": [
            "This is a tokenizer/context diagnostic, not a model-quality benchmark.",
            "Character tokenizer reports unknown characters rather than fitting on held-out data.",
            "Encoding throughput is a local microbenchmark and is not end-to-end inference latency.",
        ],
    }
    report_path = output / "tokenizer_context_comparison.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return report
