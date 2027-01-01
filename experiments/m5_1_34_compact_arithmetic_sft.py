"""M5.1.34: compact-context, operand-stratified arithmetic SFT experiment.

Research-only. This experiment fixes the earlier context-window issue by
ensuring the complete arithmetic prompt fits inside GENESIS V1's 64-token
context, and it reports exact held-out task accuracy independently of loss.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

from genesis_model.dataset import load_dataset_manifest
from genesis_model.independent_benchmark import compare_independent_reports, run_independent_benchmark
from genesis_model.instruction_data import encode_instruction_example, load_instruction_jsonl, load_instruction_splits
from genesis_model.safe_checkpoint import load_safe_checkpoint
from genesis_model.sft import SFTConfig, fine_tune_from_jsonl
from genesis_model.tokenizer import load_tokenizer
from experiments.m5_1_32_arithmetic_experiment import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE_DATA = ROOT / "data/experiments/m5_1_32_arithmetic"
BASE_RUN = ROOT / "artifacts/experiments/m5_1_32_arithmetic"
DATA_DIR = ROOT / "data/experiments/m5_1_34_compact_arithmetic_sft"
RUN_DIR = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft"
COLLECTED_ON = "2026-12-29"
SEED = 20261231
OPERATIONS = ("+", "-", "*")
OPERAND_RANGE = range(20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _answer(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"Unsupported arithmetic operator: {op}")


def _stratified_rows() -> dict[str, list[tuple[int, str, int, int]]]:
    """Split operand groups so commutative reversals cannot cross splits."""
    rng = random.Random(SEED)
    output: dict[str, list[tuple[int, str, int, int]]] = {
        "train": [], "validation": [], "test": []
    }
    for op in OPERATIONS:
        groups: dict[tuple[int, int], list[tuple[int, str, int, int]]] = {}
        for a in OPERAND_RANGE:
            for b in OPERAND_RANGE:
                group_key = (min(a, b), max(a, b)) if op in {"+", "*"} else (a, b)
                groups.setdefault(group_key, []).append((a, op, b, _answer(a, op, b)))
        group_items = list(groups.items())
        rng.shuffle(group_items)
        train_end = int(len(group_items) * 0.8)
        validation_end = train_end + int(len(group_items) * 0.1)
        split_groups = {
            "train": group_items[:train_end],
            "validation": group_items[train_end:validation_end],
            "test": group_items[validation_end:],
        }
        for split, selected in split_groups.items():
            rows = [row for _, group_rows in selected for row in group_rows]
            rng.shuffle(rows)
            output[split].extend(rows)
    for rows in output.values():
        rng.shuffle(rows)
    return output


def _write_split(path: Path, rows: list[tuple[int, str, int, int]], split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for index, (a, op, b, answer) in enumerate(rows, 1):
            prompt = f"Вычисли: {a}{op}{b}"
            record = {
                "id": f"{split}-{index:05d}",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": str(answer)},
                ],
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _copy_pretraining_sources() -> None:
    for filename in ("train.txt", "validation.txt", "test.txt"):
        source = BASE_DATA / filename
        destination = DATA_DIR / f"pretraining_{filename}"
        shutil.copyfile(source, destination)


def prepare_data() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    splits = _stratified_rows()
    for split, rows in splits.items():
        _write_split(DATA_DIR / f"{split}.jsonl", rows, split)

    _copy_pretraining_sources()
    manifest_entries = []
    for filename, split, source_description in (
        ("pretraining_train.txt", "train", "GENESIS M5.1.32 authored arithmetic corpus"),
        ("pretraining_validation.txt", "validation", "GENESIS M5.1.32 authored arithmetic corpus"),
        ("pretraining_test.txt", "test", "GENESIS M5.1.32 authored arithmetic corpus"),
        ("train.jsonl", "train", "GENESIS deterministic operand-stratified arithmetic SFT generator v1"),
        ("validation.jsonl", "validation", "GENESIS deterministic operand-stratified arithmetic SFT generator v1"),
        ("test.jsonl", "test", "GENESIS deterministic operand-stratified arithmetic SFT generator v1"),
    ):
        manifest_entries.append({
            "path": filename,
            "source": source_description,
            "license": "CC0-1.0",
            "language": "ru",
            "split": split,
            "collected_on": COLLECTED_ON,
            "preprocessing": "genesis_preprocess_text_v1",
        })
    manifest_path = DATA_DIR / "dataset_manifest.json"
    write_json(manifest_path, {"version": 1, "datasets": manifest_entries})
    loaded_manifest = load_dataset_manifest(manifest_path)

    # An additional held-out corpus uses operands outside the SFT range.
    independent_rows = []
    for a in range(20, 30):
        for b in range(20, 30):
            for op in OPERATIONS:
                independent_rows.append((a, op, b, _answer(a, op, b)))
    rng = random.Random(SEED + 1)
    rng.shuffle(independent_rows)
    independent_rows = independent_rows[:90]
    heldout_text = DATA_DIR / "independent_heldout.txt"
    heldout_text.write_text(
        "".join(f"Задача: сколько будет {a} {op} {b}? Ответ: {answer}\n"
                for a, op, b, answer in independent_rows),
        encoding="utf-8",
    )

    suite_path = DATA_DIR / "compact_arithmetic_benchmark.jsonl"
    suite_rows = []
    for index, (a, op, b, answer) in enumerate(splits["test"], 1):
        suite_rows.append({
            "case_id": f"compact-arith-{index:04d}",
            "category": "math",
            "prompt": f"<|user|>\nВычисли: {a}{op}{b}\n\n<|assistant|>\n",
            "scorer": "exact",
            "expected": str(answer),
            "max_new_tokens": 8,
            "stop_sequences": ["\n"],
        })
    suite_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in suite_rows),
        encoding="utf-8",
    )
    return {
        "manifest": str(manifest_path),
        "suite": str(suite_path),
        "heldout_text": str(heldout_text),
        "counts": {split: len(rows) for split, rows in splits.items()},
        "benchmark_cases": len(suite_rows),
        "pretraining_manifest_documents": len(loaded_manifest.records),
        "generator": "All ordered 0..19 integer operand pairs for +, -, *; commutative reverse pairs grouped into the same split.",
        "split_policy": "Deterministic 80/10/10 group-stratified split per operator; no exact expression or commutative reverse pair crosses splits.",
        "license": "CC0-1.0; generated by this repository's experiment script.",
    }


def run() -> dict:
    prepared = prepare_data()
    manifest_path = Path(prepared["manifest"])
    manifest = load_dataset_manifest(manifest_path)
    train_path = DATA_DIR / "train.jsonl"
    validation_path = DATA_DIR / "validation.jsonl"
    test_path = DATA_DIR / "test.jsonl"
    suite_path = Path(prepared["suite"])
    heldout_text = Path(prepared["heldout_text"])

    base_checkpoint = BASE_RUN / "trained/genesis_transformer.safetensors"
    base_tokenizer = BASE_RUN / "trained/tokenizer.json"
    if not base_checkpoint.is_file() or not base_tokenizer.is_file():
        raise FileNotFoundError("M5.1.32 trained V1 checkpoint/tokenizer are required before SFT")

    splits = load_instruction_splits(train_path, validation_path, test_path)
    tokenizer = load_tokenizer(base_tokenizer)
    base_model, base_config, _ = load_safe_checkpoint(base_checkpoint, "cpu")
    block_size = int(base_model.block_size)
    encoded_lengths = [
        len(encode_instruction_example(example, tokenizer).input_ids)
        for example in (*splits.train.examples, *splits.validation.examples, *splits.test.examples)
    ]
    if max(encoded_lengths) > block_size:
        raise RuntimeError("Compact SFT prompt still exceeds the base model context window")
    parameter_count = sum(parameter.numel() for parameter in base_model.parameters())
    del base_model

    config = SFTConfig(
        steps=1600,
        batch_size=8,
        learning_rate=2e-4,
        gradient_accumulation_steps=1,
        eval_interval=100,
        checkpoint_interval=400,
        lr_scheduler="cosine",
        warmup_steps=40,
        seed=SEED,
        mixed_precision="none",
        weight_decay=0.01,
        deterministic_algorithms=True,
    )
    config.validate()
    metadata_path = RUN_DIR / "sft_metadata.json"
    sft_checkpoint = RUN_DIR / "genesis_sft.safetensors"
    if metadata_path.is_file() and sft_checkpoint.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        old_config = dict(previous["training_config"])
        old_config.pop("steps", None)
        new_config = dict(config.__dict__)
        new_config.pop("steps", None)
        if old_config != new_config:
            raise RuntimeError("Existing M5.1.34 SFT run has incompatible settings")
        if previous["global_step"] < config.steps:
            fine_tune_from_jsonl(
                base_checkpoint, base_tokenizer, train_path, validation_path, RUN_DIR,
                config=config, device_name="cpu", test_path=test_path, resume_from=RUN_DIR,
            )
    elif (RUN_DIR / "sft_training_state.pt").is_file() and sft_checkpoint.is_file():
        fine_tune_from_jsonl(
            base_checkpoint, base_tokenizer, train_path, validation_path, RUN_DIR,
            config=config, device_name="cpu", test_path=test_path, resume_from=RUN_DIR,
        )
    else:
        fine_tune_from_jsonl(
            base_checkpoint, base_tokenizer, train_path, validation_path, RUN_DIR,
            config=config, device_name="cpu", test_path=test_path,
        )

    baseline_report = RUN_DIR / "baseline_benchmark.json"
    candidate_report = RUN_DIR / "sft_benchmark.json"

    def current_report(path: Path, checkpoint: Path, tokenizer_path: Path) -> bool:
        if not path.is_file():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "checkpoint_sha256": _sha256(checkpoint),
            "tokenizer_sha256": _sha256(tokenizer_path),
            "suite_sha256": _sha256(suite_path),
            "perplexity_input_sha256": _sha256(heldout_text),
            "training_manifest_sha256": _sha256(manifest_path),
        }
        return all(payload.get(key) == value for key, value in expected.items())

    if not current_report(baseline_report, base_checkpoint, base_tokenizer):
        run_independent_benchmark(
            base_checkpoint, base_tokenizer, suite_path, device_name="cpu",
            perplexity_text_path=heldout_text, training_manifest_path=manifest_path,
            report_path=baseline_report,
        )
    if not current_report(candidate_report, sft_checkpoint, RUN_DIR / "tokenizer.json"):
        run_independent_benchmark(
            sft_checkpoint, RUN_DIR / "tokenizer.json", suite_path, device_name="cpu",
            perplexity_text_path=heldout_text, training_manifest_path=manifest_path,
            report_path=candidate_report,
        )

    comparison = compare_independent_reports([baseline_report, candidate_report])
    write_json(RUN_DIR / "paired_comparison.json", comparison)
    sft_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_report.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_report.read_text(encoding="utf-8"))
    results = {item["case_id"]: item for item in candidate["results"]}
    op_stats: dict[str, dict[str, int | float]] = {}
    test_rows = _stratified_rows()["test"]
    for index, (a, op, b, answer) in enumerate(test_rows, 1):
        stats = op_stats.setdefault(op, {"passed": 0, "total": 0})
        stats["total"] += 1
        stats["passed"] += int(results[f"compact-arith-{index:04d}"]["passed"])
    for stats in op_stats.values():
        stats["accuracy"] = stats["passed"] / stats["total"] if stats["total"] else 0.0

    report = {
        "experiment": "M5.1.34 compact-context operand-stratified arithmetic SFT",
        "status": "completed",
        "purpose": "Research-only controlled SFT to test the impact of preserving the complete prompt within context; not production training.",
        "dataset": prepared,
        "context_audit": {
            "model_block_size": block_size,
            "minimum_encoded_example_tokens": min(encoded_lengths),
            "maximum_encoded_example_tokens": max(encoded_lengths),
            "all_examples_fit_full_context": max(encoded_lengths) <= block_size,
        },
        "training": {
            "checkpoint_base_sha256": _sha256(base_checkpoint),
            "sft_checkpoint": str(sft_checkpoint),
            "sft_checkpoint_sha256": _sha256(sft_checkpoint),
            "parameters": parameter_count,
            "optimizer_steps": sft_metadata["global_step"],
            "device": "cpu",
            "training_config": config.__dict__,
            "train_supervised_assistant_tokens": sft_metadata["train_supervised_assistant_tokens"],
            "validation_metrics": sft_metadata["validation_metrics"],
            "test_metrics": sft_metadata["test_metrics"],
        },
        "baseline": {
            "checkpoint_sha256": baseline["checkpoint_sha256"],
            "exact_accuracy": baseline["pass_rate"],
            "perplexity": baseline["perplexity"]["perplexity"],
        },
        "candidate": {
            "checkpoint_sha256": candidate["checkpoint_sha256"],
            "exact_accuracy": candidate["pass_rate"],
            "perplexity": candidate["perplexity"]["perplexity"],
        },
        "paired_comparison": comparison,
        "operator_metrics": op_stats,
        "limitations": [
            "Synthetic CC0 integer arithmetic only; no external or human-reviewed production corpus.",
            "Operands are 0..19; test uses held-out operand groups but the same operand range.",
            "This experiment measures exact answers on a small fixed task family, not broad mathematical reasoning.",
            "The base checkpoint was previously trained on synthetic arithmetic text; the manifest records both pretraining and SFT sources.",
            "No semantic contamination detector is present; provenance separation detects exact path/byte/normalized-document duplicates only.",
        ],
    }
    write_json(RUN_DIR / "experiment_report.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
