"""Integrity checks for the completed M5.1.35 research experiment."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

import torch

from experiments.m5_1_35_fresh_generalization import (
    _canonical_expression,
    _collect_seen_expressions,
)
from genesis_model.instruction_data import load_instruction_jsonl, encode_instruction_example
from genesis_model.safe_checkpoint import load_safe_checkpoint
from genesis_model.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
FRESH_DIR = ROOT / "data/experiments/m5_1_35_fresh_generalization"
SFT_DIR = ROOT / "data/experiments/m5_1_35_balanced_arithmetic_sft"
RUN_DIR = ROOT / "artifacts/experiments/m5_1_35_balanced_arithmetic_sft/sft_run"
ART_DIR = ROOT / "artifacts/experiments/m5_1_35_balanced_arithmetic_sft"
TOKENIZER_PATH = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft/tokenizer.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_expression(prompt: str) -> tuple[int, str, int]:
    nums = [int(value) for value in re.findall(r"\d+", prompt)]
    if len(nums) != 2:
        raise AssertionError(f"Expected two operands: {prompt!r}")
    operation = "-" if "-" in prompt else ("*" if "*" in prompt else "+")
    return _canonical_expression(nums[0], operation, nums[1])


def _fresh_suite_expression(prompt: str) -> tuple[int, str, int]:
    patterns = (
        (r"сумму чисел\s+(\d+)\s+и\s+(\d+)", "+"),
        (r"из\s+(\d+)\s+вычесть\s+(\d+)", "-"),
        (r"произведение\s+(\d+)\s+на\s+(\d+)", "*"),
    )
    for pattern, operation in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return _canonical_expression(int(match.group(1)), operation, int(match.group(2)))
    raise AssertionError(f"Cannot parse fresh evaluation prompt: {prompt!r}")


class M5135IntegrityTests(unittest.TestCase):
    def test_final_decontamination_includes_new_training_splits(self):
        report_path = FRESH_DIR / "decontamination_report_final_v2.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["overlap_count"], 0)

        expected_sources = {
            "data/experiments/m5_1_35_balanced_arithmetic_sft/train.jsonl",
            "data/experiments/m5_1_35_balanced_arithmetic_sft/validation.jsonl",
            "data/experiments/m5_1_35_balanced_arithmetic_sft/test.jsonl",
        }
        recorded_sources = {item["path"] for item in report["prior_sources"]}
        self.assertTrue(expected_sources.issubset(recorded_sources))

        seen, _ = _collect_seen_expressions()
        rows = [json.loads(line) for line in (FRESH_DIR / "fresh_arithmetic_generalization_v2.jsonl").read_text(encoding="utf-8").splitlines()]
        fresh = {_fresh_suite_expression(row["prompt"]) for row in rows}
        self.assertEqual(len(fresh), 120)
        self.assertFalse(fresh & seen)
        self.assertEqual(report["evaluation_suite"]["sha256"], _sha(FRESH_DIR / "fresh_arithmetic_generalization_v2.jsonl"))

    def test_sft_splits_are_disjoint_balanced_and_within_context(self):
        counts = {"train": 450, "validation": 135, "test": 135}
        ranges = {"train": (200, 249), "validation": (250, 274), "test": (275, 299)}
        tokenizer = load_tokenizer(TOKENIZER_PATH)
        split_expressions = {}
        split_operation_counts = {}

        for split_name, expected_count in counts.items():
            path = SFT_DIR / f"{split_name}.jsonl"
            dataset = load_instruction_jsonl(path)
            self.assertEqual(len(dataset.examples), expected_count)
            expressions = []
            operations = {"+": 0, "-": 0, "*": 0}
            low, high = ranges[split_name]
            for example in dataset.examples:
                prompt = example.messages[0].content
                expression = _split_expression(prompt)
                self.assertTrue(low <= expression[0] <= high)
                self.assertTrue(low <= expression[2] <= high)
                operations[expression[1]] += 1
                encoded = encode_instruction_example(example, tokenizer)
                self.assertLessEqual(len(encoded.input_ids), 64)
                expressions.append(expression)
            self.assertEqual(len(set(expressions)), expected_count)
            self.assertEqual(set(operations.values()), {expected_count // 3})
            split_expressions[split_name] = set(expressions)
            split_operation_counts[split_name] = operations

        self.assertFalse(split_expressions["train"] & split_expressions["validation"])
        self.assertFalse(split_expressions["train"] & split_expressions["test"])
        self.assertFalse(split_expressions["validation"] & split_expressions["test"])

        manifest = json.loads((SFT_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(all(item["license"] == "CC0-1.0" for item in manifest["datasets"]))
        self.assertEqual({item["split"] for item in manifest["datasets"]}, set(counts))

    def test_best_checkpoint_hashes_validation_selection_and_tensor_equivalence(self):
        metadata = json.loads((RUN_DIR / "sft_metadata.json").read_text(encoding="utf-8"))
        record = metadata["best_validation_checkpoint"]
        best_record_path = RUN_DIR / "best_validation.json"
        best_record = json.loads(best_record_path.read_text(encoding="utf-8"))
        self.assertEqual(record, best_record)
        self.assertEqual(metadata["global_step"], 600)
        self.assertFalse(metadata["checkpoint_selection"]["test_split_used_for_selection"])

        best_pt = RUN_DIR / record["checkpoint_file"]
        best_safe = RUN_DIR / record["safetensors_file"]
        validation_path = SFT_DIR / "validation.jsonl"
        self.assertEqual(record["validation_dataset_sha256"], _sha(validation_path))
        self.assertEqual(record["checkpoint_sha256"], _sha(best_pt))
        self.assertEqual(record["safetensors_sha256"], _sha(best_safe))
        best_row = min(metadata["validation_metrics"], key=lambda row: row["loss"])
        self.assertEqual(record["step"], best_row["step"])
        self.assertAlmostEqual(record["value"], best_row["loss"], places=9)

        safe_model, _, _ = load_safe_checkpoint(best_safe, "cpu")
        raw = torch.load(best_pt, map_location="cpu", weights_only=True)
        self.assertEqual(set(raw["model_state_dict"]), set(safe_model.state_dict()))
        for name, tensor in safe_model.state_dict().items():
            self.assertTrue(torch.equal(tensor, raw["model_state_dict"][name]), name)

    def test_report_records_narrow_in_domain_gain_without_generalization_claim(self):
        report = json.loads((ART_DIR / "experiment_report.json").read_text(encoding="utf-8"))
        heldout = report["heldout_instruction_test"]
        self.assertLess(heldout["best_validation_checkpoint"]["loss"], heldout["baseline"]["loss"])
        fresh = report["fresh_decontaminated_generalization"]
        self.assertEqual(fresh["case_count"], 120)
        self.assertEqual(fresh["baseline_passed"], 0)
        self.assertEqual(fresh["candidate_passed"], 0)
        self.assertEqual(fresh["paired_comparison"]["mcnemar_exact_two_sided_p"], 1.0)
        self.assertFalse(report["production_training"])
        self.assertFalse(report["production_checkpoint"])
        self.assertFalse(report["live_teacher_calls"])


if __name__ == "__main__":
    unittest.main()
