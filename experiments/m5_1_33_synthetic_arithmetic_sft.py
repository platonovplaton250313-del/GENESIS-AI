"""Assistant-only SFT follow-up for the isolated GENESIS arithmetic experiment."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from genesis_model.independent_benchmark import compare_independent_reports, run_independent_benchmark
from genesis_model.safe_checkpoint import load_safe_checkpoint
from genesis_model.sft import SFTConfig, fine_tune_from_jsonl
from experiments.m5_1_32_arithmetic_experiment import prepare_data, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE_DATA = ROOT / "data/experiments/m5_1_32_arithmetic"
DATA_DIR = ROOT / "data/experiments/m5_1_33_arithmetic_sft"
BASE_RUN = ROOT / "artifacts/experiments/m5_1_32_arithmetic"
RUN_DIR = ROOT / "artifacts/experiments/m5_1_33_arithmetic_sft"
ROW_PATTERN = re.compile(r"^Задача: сколько будет (-?\d+) ([+*-]) (-?\d+)\? Ответ: (-?\d+)\s*$")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_rows(path: Path) -> list[tuple[int, str, int, int]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = ROW_PATTERN.match(line)
        if not match:
            raise ValueError(f"Unexpected generated arithmetic row at {path.name}:{number}")
        a, op, b, answer = match.groups()
        rows.append((int(a), op, int(b), int(answer)))
    if not rows:
        raise ValueError(f"No arithmetic rows found in {path}")
    return rows


def _write_instruction_split(name: str, rows: list[tuple[int, str, int, int]]) -> Path:
    path = DATA_DIR / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for index, (a, op, b, answer) in enumerate(rows, 1):
            record = {
                "id": f"{name}-{index:05d}",
                "messages": [
                    {"role": "user", "content": f"Вычисли: {a} {op} {b}. Ответь только числом."},
                    {"role": "assistant", "content": str(answer)},
                ],
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def run() -> dict:
    prepare_data()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = _parse_rows(BASE_DATA / "train.txt")
    validation_rows = _parse_rows(BASE_DATA / "validation.txt")
    test_rows = _parse_rows(BASE_DATA / "test.txt")
    train_path = _write_instruction_split("train", train_rows)
    validation_path = _write_instruction_split("validation", validation_rows)
    test_path = _write_instruction_split("test", test_rows)

    base_checkpoint = BASE_RUN / "trained/genesis_transformer.safetensors"
    base_tokenizer = BASE_RUN / "trained/tokenizer.json"
    if not base_checkpoint.is_file() or not base_tokenizer.is_file():
        raise FileNotFoundError("M5.1.32 trained V1 checkpoint/tokenizer are required before SFT")

    config = SFTConfig(
        steps=1200,
        batch_size=8,
        learning_rate=3e-4,
        gradient_accumulation_steps=1,
        eval_interval=50,
        checkpoint_interval=100,
        lr_scheduler="cosine",
        warmup_steps=10,
        seed=20261230,
        mixed_precision="none",
        weight_decay=0.01,
        deterministic_algorithms=True,
    )
    config.validate()

    metadata_path = RUN_DIR / "sft_metadata.json"
    if metadata_path.is_file() and (RUN_DIR / "genesis_sft.safetensors").is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        old_config = dict(previous["training_config"])
        old_config.pop("steps", None)
        new_config = dict(config.__dict__)
        new_config.pop("steps", None)
        if old_config != new_config:
            raise RuntimeError("Existing SFT run has incompatible settings")
        if previous["global_step"] < config.steps:
            fine_tune_from_jsonl(
                base_checkpoint, base_tokenizer, train_path, validation_path, RUN_DIR,
                config=config, device_name="cpu", test_path=test_path, resume_from=RUN_DIR,
            )
    else:
        fine_tune_from_jsonl(
            base_checkpoint, base_tokenizer, train_path, validation_path, RUN_DIR,
            config=config, device_name="cpu", test_path=test_path,
        )

    sft_checkpoint = RUN_DIR / "genesis_sft.safetensors"
    sft_tokenizer = RUN_DIR / "tokenizer.json"
    suite_path = DATA_DIR / "sft_arithmetic_benchmark.jsonl"
    suite_rows = []
    for index, (a, op, b, answer) in enumerate(test_rows[:40], 1):
        suite_rows.append({
            "case_id": f"sft-heldout-{index:03d}",
            "category": "math",
            "prompt": f"<|user|>\nВычисли: {a} {op} {b}. Ответь только числом.\n\n<|assistant|>\n",
            "scorer": "exact",
            "expected": str(answer),
            "max_new_tokens": 8,
            "stop_sequences": ["\n"],
        })
    suite_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in suite_rows), encoding="utf-8")

    heldout_text = BASE_DATA / "independent_heldout.txt"
    training_manifest = BASE_DATA / "dataset_manifest.json"
    baseline_report_path = RUN_DIR / "pre_sft_benchmark.json"
    sft_report_path = RUN_DIR / "post_sft_benchmark.json"

    def report_current(report_path: Path, checkpoint: Path, tokenizer: Path) -> bool:
        if not report_path.is_file():
            return False
        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected = {
            "checkpoint_sha256": _sha256(checkpoint),
            "tokenizer_sha256": _sha256(tokenizer),
            "suite_sha256": _sha256(suite_path),
            "perplexity_input_sha256": _sha256(heldout_text),
            "training_manifest_sha256": _sha256(training_manifest),
        }
        return all(report.get(key) == value for key, value in expected.items())

    if not report_current(baseline_report_path, base_checkpoint, base_tokenizer):
        run_independent_benchmark(
            base_checkpoint, base_tokenizer, suite_path, device_name="cpu",
            perplexity_text_path=heldout_text, training_manifest_path=training_manifest,
            report_path=baseline_report_path,
        )
    if not report_current(sft_report_path, sft_checkpoint, sft_tokenizer):
        run_independent_benchmark(
            sft_checkpoint, sft_tokenizer, suite_path, device_name="cpu",
            perplexity_text_path=heldout_text, training_manifest_path=training_manifest,
            report_path=sft_report_path,
        )

    sft_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    pre = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    post = json.loads(sft_report_path.read_text(encoding="utf-8"))
    comparison = compare_independent_reports([baseline_report_path, sft_report_path])
    write_json(RUN_DIR / "paired_comparison.json", comparison)
    model, _, _ = load_safe_checkpoint(sft_checkpoint, "cpu")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model

    post_outcomes = {item["case_id"]: bool(item["passed"]) for item in post["results"]}
    operation_metrics = {}
    for index, (_, operation, _, _) in enumerate(test_rows[:40], 1):
        bucket = operation_metrics.setdefault(operation, {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += int(post_outcomes.get(f"sft-heldout-{index:03d}", False))
    for bucket in operation_metrics.values():
        bucket["accuracy"] = bucket["passed"] / bucket["total"] if bucket["total"] else 0.0

    report = {
        "experiment": "M5.1.33 assistant-only arithmetic SFT",
        "status": "completed",
        "purpose": "Research-only SFT experiment using deterministic original arithmetic tasks.",
        "dataset": {
            "train_examples": len(train_rows),
            "validation_examples": len(validation_rows),
            "test_examples": len(test_rows),
            "benchmark_cases": len(suite_rows),
            "source": "GENESIS-generated synthetic arithmetic pairs; CC0-1.0; no third-party text",
            "split_relationship": "SFT train reuses the LM-pretraining train split; validation/test are disjoint and were not used for optimizer updates in either phase.",
            "train_sha256": _sha256(train_path),
            "validation_sha256": _sha256(validation_path),
            "test_sha256": _sha256(test_path),
        },
        "config": config.__dict__,
        "base_checkpoint_sha256": _sha256(base_checkpoint),
        "sft_checkpoint": str(sft_checkpoint),
        "sft_checkpoint_sha256": sft_metadata["safe_checkpoint"]["sha256"],
        "parameters": parameter_count,
        "optimizer_steps": sft_metadata["global_step"],
        "train_supervised_assistant_tokens": sft_metadata["train_supervised_assistant_tokens"],
        "validation_metrics": sft_metadata["validation_metrics"],
        "test_metrics": sft_metadata["test_metrics"],
        "pre_sft": {
            "exact_accuracy": pre["pass_rate"],
            "perplexity": pre["perplexity"]["perplexity"],
        },
        "post_sft": {
            "exact_accuracy": post["pass_rate"],
            "perplexity": post["perplexity"]["perplexity"],
        },
        "paired_comparison": comparison,
        "operation_metrics": operation_metrics,
        "limitations": [
            "The task distribution is synthetic integer arithmetic only.",
            "This experiment cannot establish broad mathematics, reasoning or general intelligence.",
            "The SFT training split reuses the LM-pretraining train set; the SFT validation/test splits are held out from weight updates.",
            "The 40-question test is small and hand-constructed from deterministic generators.",
        ],
    }
    write_json(RUN_DIR / "experiment_report.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
