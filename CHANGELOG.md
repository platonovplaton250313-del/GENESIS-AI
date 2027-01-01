# Changelog

## 2026-12-29 — Recovery bundle assembly
- Located GENESIS source modules and milestone documentation in the saved Library.
- Materialized selected source files and reconstructed a logical package layout.
- Included native model/training/inference code, selected Dual Teacher/M5 utilities, selected tests and milestone documents.
- Excluded dependent M5 gate files whose dependencies were not recoverable; no stubs were invented.
- No weights, production datasets, API credentials or new training results were added.

## 2026-12-29 — M5.1.23 reproducibility drift audit and OSS review
- Added seed/config/source/determinism evidence with canonical SHA-256 verification.
- Added strict comparison blocking for suite, seed, code, training-config and runtime drift.
- Upgraded newly exported benchmark manifests to schema v2 with required reproducibility evidence; legacy v1 remains integrity-verifiable but is not eligible for strict comparison.
- Added current open-source integration research and a reusable autonomous engineering prompt. No upstream source, weights or datasets were copied.

## 2026-12-29 — M5.1.24 seed coverage and training artifact binding
- Unified Python/NumPy/PyTorch/CUDA seed application for pretraining and SFT.
- Persisted RNG snapshots and deterministic-policy/source/config evidence in resumable training state.
- Added resume validation and regression tests for deterministic resume behavior.

## 2026-12-29 — M5.1.25 Safetensors inference checkpoint integration
- Added safe tensor-only checkpoint export/load for GENESIS V1 and V2.
- Added companion Safetensors artifacts to pretraining and SFT while retaining `.pt` resume states.
- Verified strict loading and tied-weight V2 round-trip behavior.

## 2026-12-29 — M5.1.26 lm-evaluation-harness adapter
- Added optional `genesis-native` lm-evaluation-harness backend and packaging entry point.
- Added isolated adapter tests and optional dependency configuration; external harness remains uninstalled and unverified.
- Added architecture, OSS, integration, dataset, benchmark and next-task documentation.


## 2026-12-29 — M5.1.27 Semantic Memory Vector Index
- Added a provenance-aware vector memory store with a tested NumPy cosine baseline.
- Added optional FAISS IndexFlatIP backend and `memory-faiss` extra; FAISS installation/runtime remains unverified because package-index networking is unavailable.
- Added non-pickle NPZ persistence, JSON metadata and SHA-256 integrity verification.
- Added PEFT, FAISS, Haystack, LangGraph and OpenHands to the open-source research registry with explicit integration/defer decisions.

- Added `MODEL_SELECTION_AUDIT.md` comparing Gemma 4 E2B, Olala v1.0 mini 7A1B, Qwen3 and Phi-4-mini as external open-weight candidates; no third-party weights downloaded.
- Added Accelerate, DeepSpeed, LLaMA-Factory and Unsloth to the research/notice registries with deferred adoption decisions.

## 2026-12-29 — M5.1.28 native benchmark suite
- Extended the GENESIS-owned independent benchmark to include instruction-following cases and a separately hashed next-token/perplexity input.
- Added a 12-case original evaluation suite and a separate evaluation-only text file.
- Added six tests, including an end-to-end smoke with a temporary random checkpoint and report-hash verification.
- External lm-evaluation-harness installation remains blocked by DNS; no official task run or real model benchmark is claimed.
- No training or weight changes occurred.


## 2026-12-29 — M5.1.28-C evaluation/training separation guard
- Added fail-closed CLI requirement for the actual training manifest.
- Added exact path, raw SHA-256 and normalized-document hash comparison for every evaluation input.
- Benchmark reports bind the training-manifest hash; report comparison rejects unverified or mismatched separation evidence.
- Added five regression tests; full suite now has 96 passing tests. Added a 12-case temporary-checkpoint CLI smoke with verified manifest separation.
- Reviewed TorchTitan (BSD-3-Clause, active) as a future scale-out reference; no code copied or integrated because this runtime is CPU-only.
- No training, optimizer steps, weight changes or retained model checkpoints were created.


## 2026-12-29 — M5.1.28-B immutable evaluator pin and real-runtime preflight
- Pinned optional `lm-eval` extra to `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (upstream `0.4.14.dev0`, MIT); removed moving Git `main` dependency.
- Added `genesis_model/lm_eval_preflight.py` to verify installed package, entry-point target, real registry discovery and LM class contract.
- Added six preflight tests and a machine-readable upstream lock artifact.
- Bumped package version to 0.1.2 and built/installed the wheel into a temporary target; package import and entry-point metadata passed.
- Actual external harness runtime remains blocked because `lm-eval` is not installed and package-host DNS fails.
- Full suite: 102 passed; compileall passed. No training or weight changes.


## 2026-12-29 — M5.1.29 adapter scoring correction; package 0.1.3
- Reworked `GenesisLM` likelihood scoring to batch each target with its own maximum available causal context, using right-padding and selecting each row's last valid logit.
- Removed per-token scalar `.item()` calls from the inner scoring loop.
- Added reference parity tests for real small GENESIS V1 and V2 architectures.
- Full suite: 104 passed; compileall passed.
- External `lm-evaluation-harness` remains uninstalled due DNS/package-host restrictions; no official task run is claimed.
- No training or model-weight changes.


## 2026-12-29 — open-source upstream research refresh
- Revalidated `lm-evaluation-harness` main history, tagged release status, MIT licence and plugin guide; the existing full-SHA pin remains aligned with the latest visible 2026-12-14 main history commit.
- Reviewed TorchTitan 0.5.0 (BSD-3-Clause, PyPI release 2026-12-22, provenance on source and wheel). Retained as future scaling reference only; did not integrate against CPU-only PyTorch 2.10.0.


## 2026-12-29 — M5.1.30 benchmark uncertainty and paired comparison; package 0.1.4
- Added Wilson score intervals and explicit sample sizes to overall and per-category benchmark reports.
- Added strict report-result validation before comparison; aggregate metrics must match unique per-case outcomes.
- Added paired exact McNemar comparisons against the first report, with per-case wins/losses and discordance counts.
- Added tests for boundary intervals, invalid count inputs, known exact p-values, paired outcome accounting and inconsistent report aggregates.
- Reviewed LightEval (MIT, active), HELM (Apache-2.0, maintenance mode since 2026-06-01) and BIG-bench (Apache-2.0, archived 2026-04-17); no external packages/data were installed or copied.
- No model training or weight changes occurred.


## 2026-12-29 — M5.1.31 LightEval custom-model adapter; package 0.1.7
- Added an optional LightEval 0.13.0 dependency extra and a separate custom-model adapter for native GENESIS checkpoints.
- Added a preflight that checks the real optional runtime and the documented custom-model interface; absent package returns blocked.
- Added system-prompt support, batch decoding, safe local checkpoint paths, generation stop handling, and explicit rejections for unsupported multimodal/grammar/multi-sample requests.
- Switched the adapter to an absolute GENESIS package import so the file can be loaded dynamically by a custom evaluator.
- Added 16 targeted local tests across adapter and preflight modules. Actual LightEval package/CLI remains absent; no external evaluation run is claimed.
- No model training, optimizer steps, checkpoint creation or weight changes.


### M5.1.31-B — LightEval v0.13.0 contract hardening
- Added PMI-style `unconditioned_logprobs` from `Doc.unconditioned_query`.
- Explicitly reject `use_logits=True` in all model methods because full vocabulary logits are not exposed.
- Preflight verifies the exact v0.13.0 document and response fields needed by the adapter.
- Full project tests: 126 passed; compileall passed.
- No model training, optimizer steps, checkpoint creation or weight changes.

## 0.1.9 — M5.1.34 SFT windowing and split semantics

- SFT accepts instruction examples shorter than model context and right-pads masked batches; final possible context window is no longer omitted.
- Evaluation-data firewall now protects train and validation sources while allowing a declared test split to be used as an evaluation-only source.
- Added regression tests for short/long SFT windows and data split protection.
- Added research-only compact arithmetic SFT experiment with a retained Safetensors checkpoint and paired benchmark evidence.

## 0.1.9 release verification

- Wheel built and installed in a disposable target; 139462 bytes; SHA-256 `80a1193421896c248a28d295ae988a545e986f4fddfec7be86a5fbf6ee686f2c`.
- Package import/version and `lm_eval.models` entry point `genesis-native` verified.
- No external evaluator was installed or run.



## 0.1.10 — M5.1.35 validation-selected checkpoint and experiment audit

- Added best-validation checkpoint capture for native SFT, bound to validation dataset hash, metric, step, `.pt` hash and Safetensors hash. Resume checks and preserves the best checkpoint separately from the last checkpoint.
- Added integrity tests for best-checkpoint selection, test-split independence, resume preservation, hash/tamper detection and exact `.pt`/Safetensors tensor equality.
- Executed 600-step research-only balanced arithmetic SFT on 450/135/135 CC0 synthetic splits. Best validation step was 250; 23,840 parameters.
- Added final post-training exact-expression decontamination (2,849 prior expressions, 120 fresh cases, 0 exact overlap).
- Result is narrow: held-out in-domain SFT loss improved, but fresh arithmetic exact accuracy remained 0/120 and independent text PPL slightly worsened. No broad reasoning or intelligence gain is claimed.
- Package metadata bumped to 0.1.10. External LightEval remains uninstalled and unverified.

## 0.1.11 — M5.1.36 tokenizer/context diagnostic

- Added a reusable tokenizer diagnostic that fits CharacterTokenizer and ByteBPETokenizer on train split only, then measures validation/test/fresh-evaluation OOV behavior, token lengths and context-window coverage.
- Added exact parameter-matched GENESIS V1 configurations for fair future tokenizer training experiments.
- Added a CLI experiment and regression tests for malformed inputs, split-path separation, unseen Unicode handling and context-coverage accounting.
- Research: reviewed SUIN.AI's public product/roadmap, Mem0 (Apache-2.0) and Microsoft Agensh (MIT). No external dependency or source code was integrated.
- No model training, optimizer steps, model-weight changes or checkpoints occurred in this diagnostic cycle.


## M5.1.37-A — dataset source audit

- Added a structured registry of candidate Russian/English datasets with declared licence, provenance, risk controls and adoption status.
- Reviewed OASST1, SonexaAI ru_eng, RuTurboAlpaca, FineWeb-Edu, SmolLM-Corpus, ru-instruct and Russian Alpaca-cleaned.
- No dataset downloaded or imported; all remain pending sample-level validation or explicitly deferred/excluded.
- Added registry schema tests.

## M5.1.37-B — bounded dataset ingestion gate

- Added a provenance-preserving, bounded canonical-row ingestion gate with explicit source attestations and local card/licence hash verification.
- Added conservative OASST1 parent/assistant pairing and metadata filtering, email/phone pattern screening, exact/near-duplicate rejection, deterministic splits, and audit JSON output.
- No external dataset bytes downloaded/imported; no training authorization or model-weight changes.
