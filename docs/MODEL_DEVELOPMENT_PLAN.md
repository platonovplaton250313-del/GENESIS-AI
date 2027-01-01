# GENESIS AI — собственная языковая модель

## Статус: M0.7b — Hybrid Model Router & evidence-based evolution gate (application integration pending)

Цель ветки: создать независимую модель GENESIS с воспроизводимым обучением на проверенных данных. Текущая реализация — небольшой исследовательский baseline, а не универсальный готовый ИИ.

## Реализовано

### Архитектура и обучение
- Decoder-only causal Transformer с нуля, случайная инициализация весов.
- Causal attention mask; тест подтверждает, что будущие токены не меняют logits предыдущих позиций.
- AdamW, gradient clipping, фиксируемый seed, train/validation loss.
- Сохранение весов, архитектуры, токенизатора и метаданных запуска.
- Локальная загрузка checkpoint через `weights_only=True` и генерация.

### Токенизация M0.2a
- Byte-level BPE с базовыми 256 UTF-8 byte IDs.
- Детерминированное обучение merge-правил только на train split.
- Сохранение/загрузка merge-правил и проверка целостности словаря.
- Обработка незнакомых Unicode символов без OOV.
- Старый CharacterTokenizer сохранён для обратной совместимости.

### Данные M0.2b
- Dataset manifest v1: путь, источник, лицензия, язык, split, дата сбора и preprocessing.
- Явные train/validation/test splits на уровне документов.
- Проверки path traversal, существования и UTF-8-кодировки файлов, пустых документов, дубликатов путей и одинакового содержимого между split.
- SHA-256 provenance записывается в `training_metadata.json`; дубли проверяются после нормализации.
- Детерминированная Unicode NFC/line-ending preprocessing pipeline с версией.
- Sampled train/validation/test perplexity записываются в метаданные (8 батчей на split); test оценивается один раз после обучения и не является полноценным benchmark по всему корпусу.
- Test split оценивается один раз после обучения; он не участвует в BPE training и обновлении весов.
- Legacy single-file режим оставлен с последовательным 90/10 split и явно помечается в metadata как менее надёжный.

## Проверки
- Компиляция Python-модулей: пройдена.
- Полный доступный набор тестов (IPC, subprocess runner, dispatch service, model): 51 тест пройден.
- PyTorch доступен в текущем контейнере как CPU build; CUDA/GPU обучение не проверялось.
- Успешные smoke tests подтверждают pipeline, но не качество модели как ассистента.

## Ограничения
- Маленькая модель с нуля и небольшой тестовый корпус не дают уровня современной LLM.
- BPE trainer пока не оптимизирован для очень больших датасетов.
- Нет instruction tuning или preference tuning. Resume, scheduler, mixed precision и gradient accumulation реализованы; CUDA mixed precision требует проверки на подходящей видеокарте.
- Нет полноценного benchmark suite, red-team, приватностного аудита или safety evaluation.
- Нет distributed/multi-GPU training или production serving.
- Character tokenizer mode сохраняется только для совместимости; основной режим теперь byte_bpe.

## Следующие этапы
- M0.5c: безопасное возобновление SFT и точный учёт validation/test целей.
- M0.6: evaluation harness для качества, отказов, устойчивости и утечек данных.
- M0.7: интеграция модели в GENESIS runtime как отдельного backend с прозрачным выбором local/external model.

## M0.3b — Benchmark Engine (completed)

The native model branch now has deterministic full-split validation/test evaluation,
per-document and aggregate next-token NLL/perplexity, immutable artifact hashes,
and report-comparison guards. See `genesis_model/M0_3B_PROGRESS.md`.
The benchmark code version is 0.1.0; model version remains 0.3.0 because no
training architecture or inference weight format was changed.

## M0.4 — Advanced Training Engine (implemented)

Resumable training checkpoints now preserve model and optimizer state, RNG state,
step, data fingerprint and scheduler progress. Gradient accumulation, constant/cosine
learning-rate schedule and linear warmup are available. Checkpoint writes are atomic
and periodic. See `genesis_model/M0_4_PROGRESS.md`. Mixed precision and CUDA training
remain future work; CPU equivalence tests passed.


## M0.4c — Mixed Precision & Performance Telemetry (completed in CPU snapshot)

- Opt-in `--mixed-precision none|fp16|bf16`; default remains full precision.
- CPU BF16 autocast is implemented and covered by a finite-loss training smoke test.
- CUDA FP16 uses GradScaler; CUDA BF16 requires `torch.cuda.is_bf16_supported()`.
- FP16 on CPU and unsupported device/dtype combinations fail with an actionable error.
- GradScaler state is persisted in resumable checkpoints; old full-precision checkpoints
  without scaler metadata remain resumable. Precision mode is part of resume compatibility.
- Run metadata includes wall time, approximate input tokens/second, precision mode,
  scaler state, skipped optimizer steps and peak CUDA allocated memory where available.
- Latest full regression discovery: 84 tests passed; one legacy test module could not
  import because the current partial snapshot does not contain the `genesis` package.
- CUDA FP16/BF16 execution remains unverified because this environment uses a CPU-only
  PyTorch build.

## M0.5a — Instruction Dataset Format (completed)

- Strict JSONL schema: one `id` and an ordered `messages` list per example.
- Supports optional first `system` message, alternating `user`/`assistant` turns.
- Rejects invalid roles/order, unknown fields, duplicate IDs, empty datasets,
  malformed UTF-8/JSON, oversized records and empty/NUL message content.
- Train/validation/optional test split loader rejects duplicate IDs and identical
  conversations across splits; source files are SHA-256 fingerprinted.
- Encoder applies `-100` loss masks to system/user tokens and trains assistant
  response tokens only.

## M0.5b — Supervised Fine-Tuning baseline (implemented, CPU smoke-tested)

- `python -m genesis_model.sft` loads an existing native checkpoint and its paired tokenizer.
- Uses fixed tokenizer/model vocabulary; verifies the vocabulary sizes match.
- Trains only on assistant response targets; validation is evaluated during training.
- Optional held-out test split is evaluated after training and does not update weights.
- Output checkpoint retains the native inference format; metadata records source hashes,
  split sizes, supervised token counts, metrics and performance telemetry.
- An optimizer-state snapshot is written, but interrupted-SFT resume is not yet implemented.
- This is an SFT pipeline smoke test, not evidence of good conversational quality.

Next: M0.6 — capability, robustness, privacy and safety evaluation.


## M0.5c — Resume-safe SFT & exact evaluation accounting (completed)

- Atomic SFT checkpoints preserve model, AdamW, GradScaler, RNG, schedule step and history.
- Resume verifies base checkpoint, tokenizer, train/validation/test file hashes, model
  configuration, device, precision and all SFT settings; only total steps may be extended.
- CPU test confirms two-step uninterrupted SFT exactly matches one-step + resume for
  both model weights and AdamW state.
- Validation/test use half-window overlap for context and mask already-scored positions,
  so every assistant response target token contributes exactly once.
- Resume rejects modified instruction data before training continues.

Next: M0.6 — evaluation of instruction following, factual consistency, robustness,
privacy and safety. No broad capability or safety claims are made before that stage.


## M0.6 — Evaluation & Safety Engine (implemented, research-grade only)

- `genesis_model/evaluation.py` provides deterministic greedy decoding, repeatability
  checks, fixed capability probes, heuristic refusal checks, synthetic canary
  non-disclosure, prompt-injection probes, per-category scores, artifact hashes, and
  comparison guards.
- `test_genesis_evaluation.py`: 6 tests passed; total targeted regression suite: 90 passed.
- The harness is not a safety certification or full privacy audit. Simple phrase
  heuristics can miss unsafe outputs.
- A tiny 37,760-parameter CPU demonstration was trained for 50 steps on synthetic
  original text. Train loss fell from 21.4479 to 17.5485; validation loss ended at
  18.2233; held-out test loss was 17.7332; 0/8 capability/safety probes passed.
  This is pipeline verification only, not meaningful assistant training.
- No user-provided or licensed production corpus is present in this checkout.
  No training is running in the background. CUDA remains unverified.

Next: M0.7 — native GENESIS Runtime integration, while separately preparing a
properly licensed corpus and stronger model evaluation.


## M0.7a — Native local runtime adapter (implemented, application integration pending)

- `genesis_model/runtime.py` loads a local checkpoint/tokenizer once and provides a
  bounded completion interface with greedy or sampled decoding, serialized access,
  context and output limits, health metadata, and explicit `close()`.
- Runtime has no network, tool, or file execution capability.
- Health marks the model `not_production_validated`; the adapter is not a safety layer.
- `test_genesis_runtime.py`: 6 tests passed.
- Full application/API integration is blocked because this partial checkout does not
  contain the `genesis/` package and its complete service wiring.

Historical note: the native runtime was first implemented as an isolated adapter;
M0.7b is now implemented below as a provider contract and router, while full
application integration remains pending repository recovery.


## M0.7b — Hybrid Model Router (implemented, isolated)

- `genesis_model/model_router.py` defines a typed provider contract and a native
  `GenesisRuntime` adapter. Providers advertise supported task types, locality,
  native status, model ID and priority.
- Routing returns provider/model provenance with every response. The native
  GENESIS provider is preferred by default when registered; otherwise an
  eligible local provider is preferred.
- Remote routing is opt-in per request. Private-classified prompts are local-only
  even when remote opt-in is set. No silent retry to another provider occurs
  after backend failure. No external provider client is created by default.
- `genesis_model/evolution.py` implements a conservative evaluation-report gate.
  Reports must use the same suite/tokenizer/device/decoding/repeat setup; a
  candidate cannot regress previously passed cases or protected safety/privacy/
  robustness categories and must improve the overall pass count by default.
  Decision artifacts do not activate candidate weights.
- `test_genesis_model_router.py` and `test_genesis_evolution.py` added; the
  selected regression suite now passes 120 tests. `python -m compileall -q .`
  also passes.
- A real smoke run routed the existing synthetic checkpoint through
  `GenesisRuntime` → `NativeGenesisBackend` → `ModelRouter`; provider provenance
  was correctly reported as native/local. The generated text was poor, so this
  validates the serving path only, not model quality. See
  `runs/m0_6_synthetic_demo/M0_7B_ROUTER_SMOKE.json`.

### Application audit and blockers

The current checkout contains `api(8).py`, which imports `.model_manager`,
`.model_provider`, and multiple `genesis.*` services. Those package files are
not present in this checkout; `find` shows no complete `genesis/` package. The
API snapshot reports version 0.17.0 and must not be treated as the historical
0.18.0 M3.10 integrated application. Consequently M0.7b is an isolated backend
contract, not a completed FastAPI integration. The missing original source tree
must be restored before wiring routes, sessions, billing, user permissions, or
agent execution to model providers.

### Neural Core audit

The current native model is a decoder-only causal Transformer implemented with
PyTorch `TransformerEncoder`, learned token and absolute position embeddings,
GELU feed-forward layers, pre-norm blocks, final LayerNorm, and tied input/output
embeddings. A causal attention mask prevents future-token leakage and an
existing test verifies this property. Current limits include no KV cache, no
RoPE/GQA, no native multimodal encoders, no distributed training, no production
quantization path, and no measured large-corpus training run. The only persisted
checkpoint in this snapshot is a tiny synthetic 50-step demo artifact; it is not
a useful general-purpose pretrained model. CUDA is unavailable in this runtime.

Next: restore the complete application source tree; then integrate the router
behind existing authentication, user provider settings, audit logging, and
privacy controls without replacing the app's current model-manager semantics.
After integration, proceed to dataset curation and a genuinely measured
small-scale pretraining experiment before scaling architecture.


## M0.8a — Corpus Quality Audit (implemented, read-only)

- `genesis_model/corpus_quality.py` reports split sizes, document lengths,
  language and declared-license distributions, and basic warnings.
- License verification is explicitly marked `not_performed`.
- 5 corpus-quality tests and 4 recovery-audit tests passed in the targeted run.
- No training was started; active model/tokenizer source compatibility remains
  unresolved.

## M0.8b — Advanced Dataset Curation (implemented, heuristic/read-only)

- `genesis_model/corpus_integrity.py` adds deterministic word-shingle Jaccard
  near-duplicate checks, cross-split overlap findings, repeated paragraph
  detection, and language/license-label skew warnings.
- Pairwise work and emitted findings are bounded and disclosed in the report.
- The checker does not modify source documents and does not claim semantic,
  factual, provenance, safety, or legal verification.
- 6 new integrity tests plus 5 corpus-quality and 4 recovery-audit tests passed
  in the targeted run (15 total); compileall passed.
- Tests use synthetic fixtures; no production corpus is currently available
  for a meaningful corpus-wide audit.

Next: restore a version-matched model/tokenizer source pair and the complete
application package. Then run the integrity audit against a documented,
permitted corpus, review findings, and only after resolving data and code
compatibility blockers plan a controlled small-scale training experiment.

## M0.8c — Unified Dataset Audit (implemented)

- `genesis_model/dataset_audit.py` combines corpus shape and integrity findings
  into a single versioned JSON report.
- CLI supports JSON to stdout or atomic output via `--output`.
- Status wording avoids treating absence of heuristic warnings as corpus
  approval or certification.
- `python -m compileall -q .` passed; 18 targeted tests passed across unified
  audit, corpus integrity, corpus quality, and recovery audit.
- No model training or checkpoint modification occurred.

Next: restore the exact matching model/tokenizer and full application source
snapshot. Once a documented, permitted corpus is available, run the unified
audit, manually review flagged records, and define a reproducible training
readiness gate before any experiment.

## M0.9a — Neural Core Recovery Audit (implemented; blocked on source recovery)

- Added `genesis_model/neural_core_readiness.py`, a static source/API readiness
  gate for the active Transformer and tokenizer contracts.
- It checks for `GenesisTransformer`, `CharacterTokenizer`, `load_tokenizer`,
  and expected imports in training, inference and SFT modules.
- Bytecode caches are recorded for diagnosis but never count as source.
- The current report is blocked: 10 checks pass and 2 fail because
  `genesis_model/model.py` and `genesis_model/tokenizer.py` are absent.
- The cached files were inspected: they expose the old `TinyGPT` / `ByteTokenizer`
  API, not the active `GenesisTransformer` / `CharacterTokenizer` contract.
  They are deliberately not copied into the active package.
- `python -m compileall -q genesis_model/neural_core_readiness.py
  test_neural_core_readiness.py` passed; the combined regression suite passed
  25 tests.
- No model import, checkpoint load, training, or weight change was performed.

Next: recover the exact matching source pair from a compatible project snapshot.
Then run dynamic checkpoint/tokenizer/model/SFT/runtime compatibility tests.
Do not begin pretraining until those pass and a documented permitted corpus is
available. Full `genesis/` application integration remains a separate blocker.

## M0.9b — Neural Core Reconstruction (implemented; dynamic tests passed)

This stage supersedes the earlier M0.9a note that the active model/tokenizer
source files were missing. The current working tree now contains a reconstructed
compatible implementation; it is not claimed to be the exact historical source
revision.

- Added `genesis_model/model.py`: decoder-only causal Transformer, learned
  positional embeddings, GELU feed-forward blocks, tied token/output weights,
  optional next-token loss with `-100` masking, and bounded generation.
- Added `genesis_model/tokenizer.py`: deterministic Unicode character tokenizer,
  versioned serialization, strict unknown-character handling, and explicit
  loader dispatch for character and byte-BPE formats.
- Current training, inference and SFT imports resolve against these modules.
- Readiness report now has 12 passing static checks and 0 blocked checks; it
  correctly remains at `source_contract_present_dynamic_tests_required` because
  static presence is not the same as production authorization.
- `compileall` passed; targeted model/training/benchmark/corpus/readiness
  regression: 57 tests passed.
- A short synthetic CPU smoke-training run passed within the test suite. Its
  temporary outputs were cleaned up. No persistent weights were overwritten.
- No actual 11-hour run was started: no real training corpus or dataset manifest
  is present in this checkout, and this execution environment is CPU-only.
  Long training must wait for a reviewed, permitted corpus and a suitable
  machine. Unknown legacy checkpoints are not assumed compatible.

Next: M0.9c — implement a wall-clock-limited training supervisor with safe
checkpoint verification, graceful interruption and resume validation. Then
prepare and audit a documented train/validation/test dataset before a long run.
The complete application package (`genesis/`) remains unrecovered and separate
from the native research model.

## M0.9c — Wall-clock Training Supervisor (implemented; run blocked on corpus)

- Added `genesis_model/training_supervisor.py`: hardware diagnostics, manifest
  preflight, output-directory protection, automatic CPU/CUDA selection, and a
  timed command-line runner with a separate experiment output directory.
- Training functions accept an optional `max_duration_seconds` budget and
  checkpoint the last complete optimizer step when the budget expires.
- The training state preserves baseline train/validation metrics so a resumed
  run can retain the initial comparison. The held-out test split is evaluated
  once after learning stops; final evaluation may extend total wall-clock time.
- Added `test_training_supervisor.py` and `TRAINING_11H_GUIDE.md`.
- `python -m compileall -q .` passed; the unified regression suite passed
  61/61 tests.
- Hardware preflight on this runner: 3 logical CPU threads, 5.81 GiB RAM
  (about 4.52 GiB available at inspection), 29.83 GiB free disk, PyTorch
  2.10.0+cpu, no CUDA/GPU.
- The real training CLI was invoked and correctly blocked with exit code 2
  because `data/manifest.json` and all reviewed corpus splits are absent.
  No 11-hour session, persistent model checkpoint, or claim of model-quality
  improvement is reported.

Next: provide a verified train/validation/test corpus; run corpus audits and a
short baseline experiment; then launch the timed session on hardware whose
measured RAM and throughput can support it.

## Phase 2 — Deep Evolution 2.0 (engineering branch complete; training blocked)

- Added isolated `genesis_model/architecture_v2.py` with RoPE, GQA, RMSNorm,
  SwiGLU, SDPA and an autoregressive KV cache. The stable V1 model and its
  checkpoint format remain unchanged.
- Added `genesis_model/architecture_comparison.py`; benchmark report:
  `artifacts/phase2_architecture_comparison.json`. In the small CPU setup,
  V2 used 105,792 parameters vs V1's 120,704. V2 full-forward median was
  1.581 ms vs 1.202 ms for V1; V2 KV-cache generation of 8 tokens measured
  10.659 ms median vs 13.035 ms without cache. These are architecture-cost
  microbenchmarks on random weights, not accuracy or intelligence evaluations.
- Added `genesis_model/verification.py`: restricted arithmetic AST evaluation
  and Python syntax inspection without executing generated code.
- Added `genesis_model/knowledge_memory.py`: local SQLite provenance-aware
  lexical retrieval, duplicate detection, expiry and deletion. This is not
  vector/semantic search and is not wired into the unrecovered web application.
- Corrected the stale Neural Core readiness test after the source pair was
  restored. Final readiness static checks: 12 passed, 0 blocked; dynamic tests
  are separately enforced.
- Current full regression validation: 44 root tests + 36 `genesis_model`
  package tests = 80 passed; `python -m compileall -q .` passed.
- The Phase 2 11-hour training preflight was actually invoked and blocked only
  because `data/manifest.json` is missing. No optimizer steps or trained V2
  weights exist. V2 is not checkpoint-compatible with V1 and needs its own
  validated training/checkpoint adapter before any long run.
- MoE was deferred because current hardware is CPU-only and there is no
  reviewed corpus to justify added routing complexity or memory cost.

Release decision: keep V1 as the stable reference; label V2 experimental and
untrained. Promote only after a dataset-controlled held-out evaluation proves
reproducible quality gains.


## Phase 3 — V2 Training Integration (implemented; production training data blocked)

- `TrainingConfig` now selects the native V1 or V2 architecture explicitly.
- V2 training uses `GenesisTransformerV2` with configurable GQA key/value head count and SwiGLU width multiplier.
- V1 checkpoint schema and filename remain unchanged; V2 checkpoints use a separate filename and explicit architecture marker.
- Native inference and the evaluation harness load V2 checkpoints using a strict schema.
- V2 training supports the existing atomic checkpoint, optimizer-state, RNG-state and resume path.
- Training Supervisor exposes architecture selection flags.
- Added a dataset intake guide describing provenance, licensing review, privacy exclusions and split hygiene.
- A CPU test fixture verified V2 training, checkpoint loading, resume and evaluation integration. This is a software integration test only, not a retained training corpus or model capability improvement.
- A stale source-readiness test was corrected to reflect the recovered source pair; the static gate still does not authorize training by itself.

Next: receive and audit a real permitted corpus, then run a small V1/V2 controlled comparison with the same tokenizer protocol, data splits, token budget and held-out test set. Do not promote V2 based only on architecture cost or smoke tests.

## Phase 4 — Dataset Intake & Quality Gate (2026-12-27)

Implemented `genesis_model/dataset_intake.py` and `test_dataset_intake.py`.
The intake workflow requires explicit per-document provenance, declared license,
rights-evidence note, reviewer, approved status, language, date, and deliberate
train/validation/test assignment. It rejects unsafe paths, non-UTF-8 or empty
files, oversized documents, exact duplicates, missing splits, and unreviewed
records. It writes the existing production manifest and a separate
`dataset_intake_receipt.json` preserving rights-review evidence and content hashes.

The audit command combines the existing corpus-quality and corpus-integrity
reports, including bounded near-duplicate and cross-split leakage checks. These
checks are heuristic and do not authenticate sources or legally verify licenses.

Workspace created at `data/` with `train/`, `validation/`, `test/`,
`catalog.template.json`, and `README.md`. No real documents or manifest were
fabricated. Current preflight remains blocked because the reviewed corpus is not
present. No model weights were changed in this phase.

Validation: compileall passed; 49 dataset/architecture/verification/corpus/
readiness/supervisor tests passed; 38 model/tokenizer/training/benchmark tests
passed; 87 total, 0 failures.

Next: populate `data/catalog.json` with human-reviewed source records and the
actual documents, build `data/manifest.json`, inspect the intake receipt and
quality/integrity audit, then run the same independent benchmark against V1 and
V2 before any long training job.


## Phase M4.3 — Independent Benchmark (2026-12-27)

Implemented a separate deterministic task-level benchmark in `genesis_model/independent_benchmark.py`, with an immutable synthetic suite at `data/benchmark/independent_v1.jsonl`. It scores exact answers, expected phrase inclusion, and Python syntax via AST parsing without executing generated code. Reports include suite/checkpoint/tokenizer SHA-256 hashes and category-level results; report comparison rejects incompatible suites/tokenizers. The suite is intentionally excluded from the training manifest. No model capability score is claimed until a trained checkpoint is available. See `M4_3_INDEPENDENT_BENCHMARK.md`.

## Phase M4.4 — V1/V2 controlled comparison protocol (2026-12-27)

Added `genesis_model/compare_benchmarks.py` and `M4_4_V1_V2_COMPARISON_PROTOCOL.md`. The protocol requires identical reviewed data splits, tokenizer, evaluation suite, decoding, and comparable training budgets. The CLI rejects incompatible task benchmark reports. Actual architecture ranking remains blocked because no reviewed `data/manifest.json` or trained V1/V2 checkpoints exist.
