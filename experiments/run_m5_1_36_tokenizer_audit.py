"""Run the M5.1.36 train-only tokenizer/context diagnostic."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from genesis_model.tokenizer_diagnostics import run_tokenizer_diagnostics


def main() -> int:
    root = ROOT
    data = root / "data" / "experiments"
    sft = data / "m5_1_35_balanced_arithmetic_sft"
    fresh = data / "m5_1_35_fresh_generalization" / "fresh_arithmetic_generalization_v2.jsonl"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "artifacts" / "experiments" / "m5_1_36_tokenizer_audit")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--bpe-vocab-size", type=int, default=384)
    args = parser.parse_args()
    result = run_tokenizer_diagnostics(
        sft / "train.jsonl", sft / "validation.jsonl", sft / "test.jsonl",
        fresh, args.output, block_size=args.block_size,
        bpe_vocab_size=args.bpe_vocab_size,
    )
    print(json.dumps({
        "output": str(args.output / "tokenizer_context_comparison.json"),
        "character_vocab": result["tokenizers"]["character"]["train"]["vocab_size"],
        "byte_bpe_vocab": result["tokenizers"]["byte_bpe"]["train"]["vocab_size"],
        "parameter_matched_models": result["parameter_matched_models"],
        "training_performed": result["training_performed"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
