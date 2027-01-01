# GENESIS AI — next task

## Current completed milestone: M5.1.37-B (bounded ingestion gate; no dataset intake)

- Restored the full M5.1.35 ZIP snapshot and re-ran the prior suite: 150 tests passed before changes.
- Added `genesis_model/tokenizer_diagnostics.py` and `experiments/run_m5_1_36_tokenizer_audit.py`.
- Fitted CharacterTokenizer and ByteBPETokenizer on train split only; validation, test and fresh evaluation are encode-only. All four input paths must be distinct and are SHA-256 bound.
- Character tokenizer train-only vocabulary is 22 symbols and cannot encode any of 120 fresh natural-language prompts (6,040 unknown characters).
- Byte-BPE vocabulary is 384 and encodes all 120 fresh prompts, but prompt lengths are 89–117 tokens (median 111); none fit block_size=64, all fit 128.
- Parameter-matched V1 configurations: Character d_model=52, 37,804 parameters; Byte-BPE d_model=40, 37,800 parameters (0.0106% difference), with one layer/four heads/block 64. These configurations were measured, not trained.
- Added 3 regression tests. No optimizer steps, weight changes or checkpoints were produced.
- Reviewed SUIN.AI official public pages, Mem0 (Apache-2.0) and Microsoft Agensh (MIT). They remain research references; no external source or dependency was integrated.

## Exact continuation point — M5.1.37-C

**Pin OASST1 source evidence and run a bounded local sample audit.**

1. Obtain an immutable OASST1 commit SHA and locally save its dataset card and licence file.
2. Verify both local file hashes with `verify_source_evidence`; do not rely on the live viewer alone.
3. Obtain no more than 2,000 raw messages / 1,000 candidate pairs for the first sample.
4. Run `oasst1_to_candidate_rows`, then `audit_records`; keep raw text out of diagnostic logs.
5. Manually review a redacted sample summary and confirm attribution, source rights, privacy and safety controls.
6. Inspect split balance and near-duplicate rejection; keep validation/test/fresh evaluation disjoint.
7. Fit Byte-BPE on train only and compare vocabularies 512/1,024/2,048 with contexts 128/256/512.
8. Do not train until source, corpus, hardware and frozen-evaluation gates all pass.

## Research notes

- SUIN.AI is publicly described as a multi-model workspace/platform. Its “Superintellect” mode is listed as a 2027 roadmap item; no public base-model architecture or weights are established by the available documentation.
- Mem0 and Microsoft Agensh are useful architecture references but are not integrated.

## External evaluator and production blockers

- LightEval v0.13.0 and `lm-evaluation-harness` remain unavailable in this container because they are not installed and package-host DNS was unavailable.
- No approved production training corpus or production GENESIS checkpoint.
- Python 3.13.5; PyTorch 2.10.0+cpu; CUDA unavailable.
- No `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`; no live teacher calls.
- All M5.1.32–M5.1.36 datasets and model checkpoints are synthetic research artifacts only.


The M5.1.37-A candidate audit is recorded in `docs/M5_1_37_DATASET_SOURCE_AUDIT.md`. Registry metadata only; no datasets downloaded or approved.
