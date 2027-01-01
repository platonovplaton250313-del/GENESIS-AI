# GENESIS AI — Task Tracker

| Item | Status | Evidence |
|---|---|---|
| Locate saved GENESIS files in Library | Complete | Recovery manifest and materialized source bundle |
| Reconstruct selected package layout | Complete | `genesis_model/`, `tests/`, `docs/` |
| M5.1.23 reproducibility drift audit | Complete | `genesis_model/dual_teacher/reproducibility_audit.py` |
| M5.1.24 seed coverage and training artifact binding | Complete | `genesis_model/seed_control.py`, `tests/test_seed_control.py` |
| M5.1.25 Safetensors inference checkpoints | Complete | `genesis_model/safe_checkpoint.py`, training/SFT/inference changes |
| M5.1.26 lm-eval plugin adapter | Adapter implemented; external run pending | `genesis_model/lm_eval_adapter.py`, `pyproject.toml`, `tests/test_lm_eval_adapter.py` |
| M5.1.27 semantic vector memory | Complete (NumPy baseline); optional FAISS path blocked | `genesis_model/semantic_memory.py`, `tests/test_semantic_memory.py` |
| M5.1.28 native benchmark | Complete (12-case local suite and perplexity pipeline contract) | `genesis_model/independent_benchmark.py`, `data/benchmark/*` |
| M5.1.28-C evaluation/train split firewall | Complete (exact document overlap checks) | `_verify_eval_data_separation`, `tests/test_independent_benchmark.py` |
| Compile selected source and full selected suite | Complete | `TEST_REPORT.md`, `artifacts/unit_test_output.txt` |
| Build distributable Python wheel | Complete | `artifacts/package_build.json` |
| Recover complete canonical application | Blocked | Original service package not present in saved artifacts |
| Recover missing M5 training-gate dependencies | Blocked | `RECOVERY_MANIFEST.json` |
| Restore approved production corpus | Blocked | `DATASET_REPORT.md` |
| Restore production model checkpoint | Blocked | No retained or approved model checkpoint in snapshot |
| Live Claude/OpenAI teacher access | Blocked | Credentials absent |
| External lm-eval task benchmark | Blocked by DNS/package-host access | Optional dependency not installed; no external CLI or task result |
| Production pretraining/SFT/distillation | Blocked | No approved data, no production checkpoint, incomplete canonical runtime |
| Open-weight base model evaluation | Selected candidate; not downloaded | `MODEL_SELECTION_AUDIT.md`; Gemma 4 E2B first candidate; package/network and RAM validation required |

## Exact next item

**M5.1.28-B — External lm-evaluation-harness Runtime Validation.** See `NEXT_TASK.md`.

| M5.1.28 native benchmark | Complete (pipeline contract only) | `genesis_model/independent_benchmark.py`, `data/benchmark/*`, `tests/test_independent_benchmark.py` |
| M5.1.28 external lm-eval runtime | Blocked by DNS/package-host access | `artifacts/m5_1_28_environment.json`, `NEXT_TASK.md` |


| M5.1.28 package 0.1.1 | Complete | `genesis_ai_research-0.1.1-py3-none-any.whl`, CRC and temporary install/entry-point metadata verified; SHA-256 `a2de238ac6c04069ad8eaa15780955bdcac454d65fb1a103ca474b273ffb9a72` |

| M5.1.28-B upstream pin | Complete | `9da15d3c8b63e9558c30623c84eded26d27d6fb2` recorded in `artifacts/M5_1_28B_UPSTREAM_LOCK.json`; pyproject optional dependency pinned |
| M5.1.28-B external runtime preflight | Implemented; blocked by missing package/network | `genesis_model/lm_eval_preflight.py`, `artifacts/M5_1_28B_PREFLIGHT.json` |

| M5.1.28-B package 0.1.2 | Complete | `genesis_ai_research-0.1.2-py3-none-any.whl` SHA-256 `a3a694ad12dbe7e3d68e43dff9d40b7c68cef0faf99535e8ed23d297b9d8a6ff`; installed import and entry-point metadata verified |


| M5.1.29 adapter scoring correction | Complete | `genesis_model/lm_eval_adapter.py`; V1/V2 per-token parity tests; `docs/M5_1_29_LM_EVAL_SCORING_CONTEXT_OPTIMIZATION.md` |
| M5.1.28-B external harness runtime | Blocked by package-host DNS | `artifacts/M5_1_28B_PREFLIGHT.json`; immutable upstream commit lock |
| Package 0.1.3 | Complete | Wheel built and installed to disposable target; import version and `lm_eval.models` entry-point metadata verified |


| M5.1.30 benchmark uncertainty and paired comparison | Complete | Wilson intervals, strict per-case report validation, exact McNemar comparison; 6 new tests |
| LightEval alternative review | Researched | `OPEN_SOURCE_RESEARCH.md`; not installed/integrated |
| M5.1.28-B external harness runtime | Blocked | `artifacts/M5_1_28B_PREFLIGHT_CURRENT.json`; `lm-eval` absent and package-host DNS unavailable |

| Package 0.1.4 / benchmark 1.2.0 | Complete | Wheel build/install and `genesis-native` metadata checked; 110 tests passed; see `artifacts/M5_1_30_STATUS.json` |


| M5.1.31 LightEval adapter | Locally implemented and unit-tested; external runtime blocked | `genesis_model/lighteval_adapter.py`, `genesis_model/lighteval_preflight.py`, `tests/test_lighteval_adapter.py`, `tests/test_lighteval_preflight.py` |
| LightEval external CLI/task | Blocked by absent dependency and DNS/package-host access | `artifacts/M5_1_31_LIGHTEVAL_PREFLIGHT.json` |
| M5.1.31 PMI and explicit capability handling | Complete locally | `unconditioned_logprobs` supported; `use_logits=True` rejected in all three request methods; preflight checks Doc/ModelResponse fields |
| Package 0.1.7 | Complete | Wheel build/install/import passed; 138358 bytes; SHA-256 `85878a8fd68775698c387a7e885c8e5683a3ca97f9f941f51ba7c6465a8655d5`; optional LightEval extra metadata verified |

| Stage | Task | Status | Evidence |
|---|---|---|---|
| M5.1.32 | Train GENESIS V1 on original synthetic arithmetic corpus (600 optimizer steps) | Complete, research-only; arithmetic accuracy unchanged at 0/40 | `artifacts/experiments/m5_1_32_arithmetic/experiment_report.json` |
| M5.1.33 | Initial assistant-only arithmetic SFT (1,200 steps) | Complete, diagnostic failure: prompts exceeded 64-token context; exact accuracy 1/40 | `artifacts/experiments/m5_1_33_arithmetic_sft/experiment_report.json` |
| M5.1.34 | Fix SFT short/long window handling and benchmark train/validation/test semantics | Complete | `genesis_model/sft.py`, `genesis_model/independent_benchmark.py`, `tests/test_sft_windowing.py`, `tests/test_independent_benchmark.py` |
| M5.1.34 | Compact-context operand-stratified SFT (1,600 steps) | Complete, research-only; 8/119 exact answers, all subtraction; perplexity trade-off | `artifacts/experiments/m5_1_34_compact_arithmetic_sft/experiment_report.json` |
| M5.1.35 | Validation-selected checkpoint, balanced arithmetic SFT and post-training decontamination | Complete, research-only; no fresh-suite exact gain | `artifacts/M5_1_35_STATUS.json`, `docs/M5_1_35_VALIDATION_SELECTED_SFT_GENERALIZATION.md` |
| M5.1.31-C | Real LightEval v0.13.0 runtime | Blocked by missing dependency and DNS/package-host access | `artifacts/M5_1_31_LIGHTEVAL_PREFLIGHT.json` |
| Production corpus/checkpoint | Restore source-reviewed production dataset and retained canonical checkpoint | Blocked | `DATASET_REPORT.md`, `MODEL_TRAINING_LOG.md` |

| Release item | Status | Evidence |
|---|---|---|
| Package 0.1.9 | Complete | Wheel built and installed to disposable target; 139462 bytes; SHA-256 `80a1193421896c248a28d295ae988a545e986f4fddfec7be86a5fbf6ee686f2c`; import and entry-point metadata verified |
| M5.1.34 candidate checkpoint audit | Complete, research-only | `artifacts/M5_1_34_CHECKPOINT_AUDIT.json`; Safetensors/.pt tensor equality passed |
| M5.1.35 best-validation checkpoint | Complete, research-only | `artifacts/M5_1_35_CHECKPOINT_AUDIT.json`; separate `.pt` and Safetensors; test split not used for selection |



| M5.1.35 final decontamination | Complete | 2,849 prior exact arithmetic triples; frozen 120-case fresh suite has 0 exact overlaps including the new M5.1.35 train/validation/test files; report `decontamination_report_final_v2.json` |
| M5.1.35 integrity regression suite | Complete | `tests/test_m5_1_35_integrity.py`; 4 tests for decontamination, split uniqueness/context, checkpoint hashes/tensor parity and honest generalization report |
| M5.1.35 package 0.1.10 | Built and locally install-verified | `artifacts/package_build_m5_1_35.json` and wheelhouse artifact |
| M5.1.36 | Generalization-failure diagnosis and tokenizer/context capacity comparison | Next | `NEXT_TASK.md` |

| Package 0.1.10 | Built and locally install-verified | Wheel 141609 bytes, SHA-256 `c8417182b2370586bbc43332935ef82b4782e624c9d61580a2480cb414d5302f`; import/distribution version and `lm_eval.models` entry-point metadata verified |
| M5.1.35 full tests | Complete | 150 passed, 0 failed with `ResourceWarning` treated as errors; compileall passed |


| M5.1.36 tokenizer/context diagnostic | Complete (diagnostic only) | `genesis_model/tokenizer_diagnostics.py`, `experiments/run_m5_1_36_tokenizer_audit.py`, `artifacts/experiments/m5_1_36_tokenizer_audit/tokenizer_context_comparison.json` |
| M5.1.36 train-only split isolation | Complete | Character/BPE tokenizers are fitted on train only; all four data paths are distinct and SHA-256 recorded; fresh-eval OOV/context accounting tested |
| SUIN.AI / Mem0 / Agensh research | Complete (research only) | `OPEN_SOURCE_RESEARCH.md`; no external code or dependencies integrated |
| Package 0.1.11 | Complete | Wheel built and installed in disposable target; import/version and `genesis-native` entry-point metadata verified; `artifacts/package_build_m5_1_36.json` |

**Exact next item: M5.1.37 — broader licensed corpus and context-scaling readiness.**

| M5.1.37-A dataset-source audit | Complete (metadata research only) | `data/research/dataset_source_registry_m5_1_37.json`, `docs/M5_1_37_DATASET_SOURCE_AUDIT.md`; no downloads/imports/training |
| M5.1.37-A registry validation | Complete | `tests/test_dataset_source_registry.py` |

**Exact next item: M5.1.37-B — bounded sample audit and ingestion-gate implementation.**


| M5.1.37-B ingestion gate | Complete, isolated and unit-tested; no dataset ingested | `genesis_model/dataset_ingestion_gate.py`, `tests/test_dataset_ingestion_gate.py`, `docs/M5_1_37_DATASET_SOURCE_AUDIT.md` |
| Package 0.1.12 | Built and locally install-verified | `artifacts/package_build_m5_1_37b.json` |

**Exact next item: M5.1.37-C — pin OASST1 source evidence and run a bounded local sample audit.**
