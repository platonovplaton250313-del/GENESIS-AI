"""Finish M5.1.35 evaluation from already-saved weights; no optimizer updates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from genesis_model.independent_benchmark import run_independent_benchmark
from experiments.m5_1_35_arithmetic_sft import (
    ART, BASE_CHECKPOINT, DATA, FRESH_SUITE, FRESH_TEXT, OLD_MANIFEST,
    TOKENIZER_PATH, _paired_summary, _evaluate_instruction_split,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ART / "sft_run"
BEST = RUN / "genesis_sft_best_validation.safetensors"
if not BEST.is_file():
    raise FileNotFoundError(BEST)

baseline_report_path = ART / "baseline_best_comparison.json"
candidate_report_path = ART / "candidate_best_comparison.json"
baseline_report = run_independent_benchmark(
    BASE_CHECKPOINT, TOKENIZER_PATH, FRESH_SUITE,
    device_name="cpu", perplexity_text_path=FRESH_TEXT,
    training_manifest_path=OLD_MANIFEST,
    report_path=baseline_report_path,
)
candidate_report = run_independent_benchmark(
    BEST, TOKENIZER_PATH, FRESH_SUITE,
    device_name="cpu", perplexity_text_path=FRESH_TEXT,
    training_manifest_path=DATA / "dataset_manifest.json",
    report_path=candidate_report_path,
)
paired = _paired_summary(baseline_report, candidate_report)
baseline_test_metrics = _evaluate_instruction_split(
    BASE_CHECKPOINT, TOKENIZER_PATH, DATA / "test.jsonl"
)
best_test_metrics = _evaluate_instruction_split(
    BEST, TOKENIZER_PATH, DATA / "test.jsonl"
)

metadata = json.loads((RUN / "sft_metadata.json").read_text(encoding="utf-8"))
record = metadata["best_validation_checkpoint"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
summary = {
    "stage": "M5.1.35",
    "status": "completed_research_only",
    "optimizer_steps": metadata["global_step"],
    "best_validation": record,
    "last_validation": metadata["validation_metrics"][-1],
    "test_split_not_used_for_checkpoint_selection": metadata["checkpoint_selection"]["test_split_used_for_selection"] is False,
    "heldout_instruction_test": {
        "baseline": baseline_test_metrics,
        "best_validation_checkpoint": best_test_metrics,
    },
    "fresh_decontaminated_generalization": {
        "suite_sha256": candidate_report["suite_sha256"],
        "case_count": candidate_report["case_count"],
        "baseline_passed": baseline_report["passed_cases"],
        "candidate_passed": candidate_report["passed_cases"],
        "baseline_perplexity": baseline_report["perplexity"]["perplexity"],
        "candidate_perplexity": candidate_report["perplexity"]["perplexity"],
        "paired_comparison": paired,
        "baseline_training_manifest_sha256": baseline_report["training_manifest_sha256"],
        "candidate_training_manifest_sha256": candidate_report["training_manifest_sha256"],
        "both_separation_checks": [baseline_report["training_separation"]["status"], candidate_report["training_separation"]["status"]],
    },
    "checkpoints": {
        "base_sha256": sha(BASE_CHECKPOINT),
        "best_validation_safetensors_sha256": sha(BEST),
        "final_safetensors_sha256": sha(RUN / "genesis_sft.safetensors"),
        "resume_state_sha256": sha(RUN / "sft_training_state.pt"),
    },
    "training_performed": True,
    "production_training": False,
    "production_checkpoint": False,
    "live_teacher_calls": False,
    "limitations": [
        "All examples are synthetic deterministic CC0 integer-arithmetic instructions.",
        "The test set and benchmark are fixed GENESIS-authored probes, not a standardized mathematics benchmark.",
        "Exact expression decontamination covers previous .txt/.jsonl corpora; semantic or paraphrase leakage is not assessed.",
        "M5.1.35 candidate was fine-tuned from the M5.1.34 final checkpoint; the paired result measures this additional SFT update only on the fixed suite.",
        "No general reasoning or intelligence claim follows from these results.",
    ],
}
(ART / "experiment_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "status": summary["status"],
    "optimizer_steps": summary["optimizer_steps"],
    "best_validation_step": record["step"],
    "best_validation_loss": record["value"],
    "heldout_instruction_test": summary["heldout_instruction_test"],
    "fresh_generalization": summary["fresh_decontaminated_generalization"],
    "report": str((ART / "experiment_report.json").relative_to(ROOT)),
}, ensure_ascii=False, indent=2))
