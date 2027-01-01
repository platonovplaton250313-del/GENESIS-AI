# GENESIS AI — dataset status

## Current audited state

- Approved production corpus: **0 verified rows** in the recovered bundle.
- Human approval of source rights and quality: **not evidenced**.
- Distillation examples from live Claude/OpenAI responses: **0 verified**.
- Training data used in the latest tiny smoke run: original synthetic in-test text only; not a production dataset and not retained as a training corpus.
- Train/validation/test leakage: historical schema and split tests exist, but no production manifest is available for audit.

## Gate

Production training remains blocked until source licences/permissions, manifest and hashes, intake receipt, split integrity, quality review and the final human approval chain are present. Synthetic unit-test fixtures must never be treated as approved model data.

## Current next action

Recover/curate a lawful, documented public or user-authored training corpus. Record per-source provenance and licence evidence, deduplicate before splitting, maintain a held-out evaluation firewall, and request a human approval only after a complete report exists.


## Semantic vector memory status — 2026-12-29

- A vector index is now implemented, but no embedding model or production embedding corpus is included.
- All vectors must be provided by a separately evaluated encoder; GENESIS token embeddings are not asserted to be semantic sentence embeddings.
- FAISS is an optional uninstalled accelerator. The tested implementation uses NumPy exact cosine search.

## M5.1.28 evaluation-only data

- Added a small original 12-case task suite at `data/benchmark/independent_v1.jsonl`.
- Added separate original held-out text at `data/benchmark/heldout_lm_v1.txt` for next-token/perplexity pipeline checks.
- These files are benchmark inputs only; they are not in the training manifest and have not been approved as training data.
- The end-to-end benchmark smoke uses a temporary random model and proves only that scoring/reporting runs. It is not a model-quality result.


## M5.1.28-C — benchmark/train separation guard

- The native evaluator now accepts the exact training manifest used for a model run.
- It rejects evaluation files sharing a resolved path, raw SHA-256 or preprocessing-normalized document SHA-256 with any manifest record.
- Comparison reports require a passed separation record and the same training-manifest hash.
- This check covers exact documents only. It does not detect semantic overlap, paraphrases or benchmark examples embedded in larger training documents; broader decontamination still requires corpus-level review.
- No production training manifest currently exists, so there is no production dataset against which to run this audit. Synthetic test manifests are used only in unit tests.

## M5.1.34 compact arithmetic SFT dataset

- Generator: `experiments/m5_1_34_compact_arithmetic_sft.py`, repository-authored deterministic integer-operation generator, CC0-1.0.
- Operand domain: 0–19; operators: addition, subtraction, multiplication.
- Deterministic 80/10/10 group split per operator. For commutative operations, reverse operand pairs are assigned to the same split.
- Train 963 examples; validation 118; test 119. Benchmark evaluates only held-out test cases; independent PPL text uses operands 20–29.
- Prompt context audit with the paired tokenizer: min 45, max 49 tokens, model block size 64. All prompts fit completely.
- Combined manifest records M5.1.32 pretraining sources plus M5.1.34 SFT sources. Separation checks protect train and validation files; explicit test files are treated as evaluation-only.
- This is synthetic arithmetic research data, not a source-reviewed production corpus and not representative of general language use.



## M5.1.35 balanced arithmetic SFT data (CC0-1.0, research-only)

- Files: `data/experiments/m5_1_35_balanced_arithmetic_sft/{train,validation,test}.jsonl` and `dataset_manifest.json`.
- Train: 450 examples, operands 200–249; validation: 135 examples, 250–274; test: 135 examples, 275–299. Operations are balanced among addition, subtraction and multiplication.
- Exact expression triples are unique across all three splits; commutative operands are normalized. All encoded examples fit within the 64-token model context.
- The fresh evaluation suite has 120 cases (40 per operation), with alternate Russian phrasings and operands 20–99. A final audit performed after all M5.1.35 split files existed scanned every `.txt`/`.jsonl` under `data/experiments` except the evaluation suite and held-out PPL text being tested. It found 2,849 previous exact expression triples and zero overlap with the 120 cases.
- Report: `data/experiments/m5_1_35_fresh_generalization/decontamination_report_final_v2.json`. The earlier `decontamination_report_v2.json` is marked superseded because it predates the new M5.1.35 SFT data.
- Exact-triple checking does not detect semantically equivalent or paraphrased expressions; this is not a full semantic decontamination certification.
- These generated data are not an approved production corpus. The production corpus count remains zero.


## M5.1.37-A — external dataset candidate audit

- Candidate metadata and licence declarations are recorded in `data/research/dataset_source_registry_m5_1_37.json`.
- First sample-audit candidate: OpenAssistant/oasst1 (Apache-2.0 declared; multilingual human-generated conversations), subject to filtering review/deletion/spam/detoxify metadata and PII/safety checks.
- Secondary baseline candidate: SonexaAI/ru_eng-dataset (CC-BY-4.0 declared; 60k synthetic short bilingual prompts).
- FineWeb-Edu is blocked for underlying-source/Common Crawl Terms review; SmolLM-Corpus is too large for current host; CC-BY-NC Russian Alpaca data is excluded from a broadly reusable corpus.
- Downloads: 0; imported rows: 0; training authorization: false. This is a source review, not dataset ingestion.
