"""Balanced, held-out SFT follow-up using validation-selected checkpoints.

This research experiment trains on operands 200..249, validates on 250..274,
and tests on 275..299. It does not use or overwrite the frozen M5.1.35
20..99 generalization suite or the 100..199 held-out perplexity text.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from genesis_model.instruction_data import load_instruction_splits, encode_instruction_example
from genesis_model.independent_benchmark import run_independent_benchmark, _exact_mcnemar_p_value, _wilson_interval
from genesis_model.safe_checkpoint import load_safe_checkpoint
from genesis_model.sft import SFTConfig, _evaluate, _evaluation_windows, _prepare_examples, fine_tune_from_jsonl
from genesis_model.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/experiments/m5_1_35_balanced_arithmetic_sft"
ART = ROOT / "artifacts/experiments/m5_1_35_balanced_arithmetic_sft"
BASE_CHECKPOINT = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft/genesis_sft.safetensors"
TOKENIZER_PATH = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft/tokenizer.json"
FRESH_SUITE = ROOT / "data/experiments/m5_1_35_fresh_generalization/fresh_arithmetic_generalization_v2.jsonl"
FRESH_TEXT = ROOT / "data/experiments/m5_1_35_fresh_generalization/fresh_heldout_text_v2.txt"
OLD_MANIFEST = ROOT / "data/experiments/m5_1_34_compact_arithmetic_sft/dataset_manifest.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(example_id: str, prompt: str, answer: int) -> dict:
    return {
        "id": example_id,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": str(answer)},
        ],
    }


def _generate_split(seed: int, count_per_operator: int, low: int, high: int, prefix: str) -> list[dict]:
    rng = random.Random(seed)
    specifications = [
        ("add", "+", "Вычисли: {a}+{b}", lambda a, b: a + b),
        ("subtract", "-", "Вычисли: {a}-{b}", lambda a, b: a - b),
        ("multiply", "*", "Вычисли: {a}*{b}", lambda a, b: a * b),
    ]
    rows = []
    seen: set[tuple[int, str, int]] = set()
    for name, operation, template, solve in specifications:
        pairs = []
        while len(pairs) < count_per_operator:
            a = rng.randint(low, high)
            b = rng.randint(low, high)
            if operation == "-" and a <= b:
                a, b = max(a, b), min(a, b)
            if operation in {"+", "*"} and a > b:
                a, b = b, a
            triple = (a, operation, b)
            if triple in seen:
                continue
            seen.add(triple)
            pairs.append((a, b))
        for index, (a, b) in enumerate(pairs, 1):
            rows.append(_row(
                f"{prefix}-{name}-{index:04d}",
                template.format(a=a, b=b),
                solve(a, b),
            ))
    rng.shuffle(rows)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _write_manifest() -> Path:
    manifest_path = DATA / "dataset_manifest.json"
    records = []
    for filename, split in (("train.jsonl", "train"), ("validation.jsonl", "validation"), ("test.jsonl", "test")):
        records.append({
            "path": filename,
            "source": "GENESIS deterministic arithmetic instruction generator M5.1.35",
            "license": "CC0-1.0",
            "language": "ru",
            "split": split,
            "collected_on": "2026-12-29",
            "preprocessing": "genesis_preprocess_text_v1",
        })
    manifest_path.write_text(json.dumps({"version": 1, "datasets": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _evaluate_instruction_split(checkpoint: Path, tokenizer_path: Path, dataset_path: Path, batch_size: int = 8) -> dict:
    model, _, _ = load_safe_checkpoint(checkpoint, "cpu")
    tokenizer = load_tokenizer(tokenizer_path)
    from genesis_model.instruction_data import load_instruction_jsonl
    dataset = load_instruction_jsonl(dataset_path)
    encoded, _, supervised = _prepare_examples(dataset.examples, tokenizer, model.block_size, "heldout-test")
    windows = _evaluation_windows(encoded, model.block_size)
    config = SFTConfig(steps=1, batch_size=batch_size, eval_interval=1, checkpoint_interval=1)
    metrics = _evaluate(model, encoded, windows, config, model.block_size, __import__("torch").device("cpu"), "none")
    return {**metrics, "examples": len(dataset.examples), "supervised_tokens_expected": supervised, "dataset_sha256": dataset.sha256}


def _paired_summary(baseline_report: dict, candidate_report: dict) -> dict:
    baseline = {item["case_id"]: item["passed"] for item in baseline_report["results"]}
    candidate = {item["case_id"]: item["passed"] for item in candidate_report["results"]}
    if set(baseline) != set(candidate):
        raise ValueError("Benchmark case IDs differ between baseline and candidate")
    wins = sum(not baseline[key] and candidate[key] for key in baseline)
    losses = sum(baseline[key] and not candidate[key] for key in baseline)
    return {
        "paired_cases": len(baseline),
        "baseline_passed": sum(baseline.values()),
        "candidate_passed": sum(candidate.values()),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "both_pass": sum(baseline[key] and candidate[key] for key in baseline),
        "both_fail": sum(not baseline[key] and not candidate[key] for key in baseline),
        "mcnemar_exact_two_sided_p": _exact_mcnemar_p_value(wins, losses),
        "baseline_wilson_95": _wilson_interval(sum(baseline.values()), len(baseline)),
        "candidate_wilson_95": _wilson_interval(sum(candidate.values()), len(candidate)),
        "note": "Same frozen cases, same tokenizer and greedy decoding; candidate adds M5.1.35 SFT updates to the baseline weights.",
    }


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    output_dir = ART / "sft_run"
    if output_dir.exists():
        raise FileExistsError("M5.1.35 SFT run already exists; refusing to repeat optimizer updates")

    train = _generate_split(351351, 150, 200, 249, "train")
    validation = _generate_split(351352, 45, 250, 274, "validation")
    test = _generate_split(351353, 45, 275, 299, "test")
    _write_jsonl(DATA / "train.jsonl", train)
    _write_jsonl(DATA / "validation.jsonl", validation)
    _write_jsonl(DATA / "test.jsonl", test)
    manifest_path = _write_manifest()
    # Validate semantic disjointness by pair/operator across all splits.
    all_rows = train + validation + test
    expressions = []
    import re
    for row in all_rows:
        prompt = row["messages"][0]["content"]
        nums = [int(value) for value in re.findall(r"\d+", prompt)]
        operation = "-" if "-" in prompt else ("*" if "*" in prompt else "+")
        expressions.append((nums[0], operation, nums[1]))
    if len(set(expressions)) != len(expressions):
        raise RuntimeError("M5.1.35 SFT contains repeated arithmetic expression triples")

    splits = load_instruction_splits(DATA / "train.jsonl", DATA / "validation.jsonl", DATA / "test.jsonl")
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    model, model_config, _ = load_safe_checkpoint(BASE_CHECKPOINT, "cpu")
    lengths = [len(__import__("genesis_model.instruction_data", fromlist=["encode_instruction_example"]).encode_instruction_example(example, tokenizer).input_ids)
               for split in (splits.train, splits.validation, splits.test) for example in split.examples]
    if max(lengths) > model.block_size:
        raise RuntimeError(f"SFT examples exceed context: max={max(lengths)} block={model.block_size}")

    training_config = SFTConfig(
        steps=600,
        batch_size=8,
        learning_rate=1.0e-4,
        gradient_accumulation_steps=1,
        eval_interval=50,
        checkpoint_interval=100,
        lr_scheduler="cosine",
        warmup_steps=20,
        seed=351354,
        mixed_precision="none",
        weight_decay=0.01,
        deterministic_algorithms=True,
    )
    result = fine_tune_from_jsonl(
        BASE_CHECKPOINT,
        TOKENIZER_PATH,
        DATA / "train.jsonl",
        DATA / "validation.jsonl",
        output_dir,
        config=training_config,
        device_name="cpu",
        test_path=DATA / "test.jsonl",
    )
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    best_record = metadata.get("best_validation_checkpoint")
    if not best_record or best_record["metric"] != "validation_loss":
        raise RuntimeError("SFT did not produce a validation-selected checkpoint")
    best_checkpoint = Path(result["best_validation_safetensors"])
    best_validation_test_metrics = _evaluate_instruction_split(
        best_checkpoint, TOKENIZER_PATH, DATA / "test.jsonl"
    )
    final_test_metrics = _evaluate_instruction_split(
        Path(result["safe_checkpoint"]), TOKENIZER_PATH, DATA / "test.jsonl"
    )

    # Benchmark both the old baseline and the new validation-selected candidate
    # against the already frozen M5.1.35 generalization suite.
    baseline_manifest = OLD_MANIFEST
    baseline_report = run_independent_benchmark(
        BASE_CHECKPOINT, TOKENIZER_PATH, FRESH_SUITE,
        device_name="cpu", perplexity_text_path=FRESH_TEXT,
        training_manifest_path=baseline_manifest,
        report_path=ART / "baseline_fresh_suite.json",
    )
    candidate_report = run_independent_benchmark(
        best_checkpoint, TOKENIZER_PATH, FRESH_SUITE,
        device_name="cpu", perplexity_text_path=FRESH_TEXT,
        training_manifest_path=manifest_path,
        report_path=ART / "best_validation_fresh_suite.json",
    )
    paired = _paired_summary(baseline_report, candidate_report)

    summary = {
        "stage": "M5.1.35",
        "status": "completed_research_only",
        "dataset": {
            "license": "CC0-1.0",
            "train_examples": len(train),
            "validation_examples": len(validation),
            "test_examples": len(test),
            "train_operands": "200..249",
            "validation_operands": "250..274",
            "test_operands": "275..299",
            "unique_split_expression_triples": len(set(expressions)),
            "min_encoded_tokens": min(lengths),
            "max_encoded_tokens": max(lengths),
            "model_block_size": model.block_size,
            "sha256": {name: _sha(DATA / name) for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "dataset_manifest.json")},
        },
        "training": {
            "base_checkpoint_sha256": _sha(BASE_CHECKPOINT),
            "total_optimizer_steps": result["global_step"],
            "parameters": result["parameters"],
            "device": "cpu",
            "validation_history": metadata["validation_metrics"],
            "best_validation_checkpoint": best_record,
            "best_validation_checkpoint_sha256": _sha(best_checkpoint),
            "final_checkpoint_sha256": _sha(Path(result["safe_checkpoint"])),
            "best_validation_checkpoint_test_metrics": best_validation_test_metrics,
            "final_checkpoint_test_metrics": final_test_metrics,
            "test_split_used_for_selection": metadata["checkpoint_selection"]["test_split_used_for_selection"],
        },
        "fresh_generalization": {
            "suite_sha256": _sha(FRESH_SUITE),
            "heldout_text_sha256": _sha(FRESH_TEXT),
            "baseline_passed": baseline_report["passed_cases"],
            "candidate_best_validation_passed": candidate_report["passed_cases"],
            "case_count": candidate_report["case_count"],
            "baseline_perplexity": baseline_report["perplexity"]["perplexity"],
            "candidate_perplexity": candidate_report["perplexity"]["perplexity"],
            "paired_case_summary": paired,
        },
        "production_training": False,
        "production_checkpoint": False,
        "live_teacher_calls": False,
        "limitations": [
            "All M5.1.35 examples are synthetic deterministic CC0 arithmetic instructions.",
            "The fresh exact benchmark is fixed and GENESIS-authored, not a standardized mathematics benchmark.",
            "The fresh benchmark is decontaminated by exact expression triples from previous experiment corpora; semantic paraphrase contamination is not established.",
            "The experiment measures narrow exact arithmetic behavior, not general reasoning or intelligence.",
        ],
    }
    (ART / "experiment_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "training": summary["training"],
        "fresh_generalization": summary["fresh_generalization"],
        "report": str((ART / "experiment_report.json").relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
