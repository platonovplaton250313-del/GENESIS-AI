# M5.1.36 — Tokenizer and context-capacity diagnostic

## Scope

This experiment follows the M5.1.35 generalization failure. It does not train a model or select a checkpoint. It measures whether the current tokenizer choices can represent the existing held-out prompts and fit them inside the V1 context window.

## Method

- Data: M5.1.35 CC0-1.0 synthetic instruction splits (450 train, 135 validation, 135 test) plus the frozen fresh generalization suite (120 cases).
- CharacterTokenizer and ByteBPETokenizer are fitted on `train.jsonl` only.
- Validation, test and fresh evaluation are used only for encoding/diagnostics.
- The four input paths are required to be distinct; SHA-256 hashes are included in the machine-readable report.
- V1 model parameter counts are measured by constructing actual `GenesisTransformer` instances. Both configurations use block size 64, one layer and four heads; `d_model` is selected to minimize parameter-count difference.
- Encoding speed is a local Python microbenchmark and is not end-to-end inference latency.

## Results

| Metric | Character | Byte-BPE |
|---|---:|---:|
| Vocabulary size | 22 | 384 |
| Train examples encodable | 450/450 | 450/450 |
| Validation examples encodable | 135/135 | 135/135 |
| Test examples encodable | 135/135 | 135/135 |
| Fresh prompts encodable | 0/120 | 120/120 |
| Fresh prompt median length | N/A (OOV) | 111 tokens |
| Fresh prompt p90 | N/A (OOV) | 117 tokens |
| Fresh prompt coverage at context 64 | 0% | 0% |
| Fresh prompt coverage at context 128 | 0% | 100% |

CharacterTokenizer's train-only vocabulary is inadequate for natural-language prompts: 120/120 fresh prompts contain unknown symbols, with 6,040 unknown characters in total. The prior training path's character vocabulary was assembled from train + validation + test; this diagnostic intentionally avoids that leakage pattern.

Byte-BPE represents all fresh prompts, but because its merges were learned only from narrow arithmetic instructions, it compresses those prompts poorly. The current 64-token context cannot contain any fresh prompt; 128 tokens contain all 120.

## Parameter-matched configurations

| Field | Character | Byte-BPE |
|---|---:|---:|
| Vocabulary | 22 | 384 |
| d_model | 52 | 40 |
| n_heads | 4 | 4 |
| n_layers | 1 | 1 |
| block_size | 64 | 64 |
| Parameters | 37,804 | 37,800 |

Relative parameter-count difference: 0.0106%. These are proposed matched configurations, not trained models.

## Decision

- Do not train on the M5.1.35 arithmetic-only corpus again to claim general language ability.
- Retain byte-level BPE as the safer Unicode coverage baseline, but do not assume the current 384-token merge vocabulary is adequate for general Russian/English text.
- The next training comparison requires a properly licensed, broader language/instruction corpus, tokenizer fitting on train only, a context window of at least 128 for this evaluation suite, and parameter/compute-matched runs.
- No model weights changed; no checkpoint was created; no benchmark accuracy was measured.

## Artifacts

- `artifacts/experiments/m5_1_36_tokenizer_audit/tokenizer_context_comparison.json`
- `artifacts/experiments/m5_1_36_tokenizer_audit/character_tokenizer_train_only.json`
- `artifacts/experiments/m5_1_36_tokenizer_audit/byte_bpe_tokenizer_train_only.json`
