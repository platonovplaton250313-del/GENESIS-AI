# GENESIS AI — Master Development Roadmap

This plan separates model research, data preparation, evaluation, application
engineering, and release. A milestone is marked complete only when its code and
verification evidence exist. A test on synthetic fixtures is a software test,
not proof that the model has learned a capability.

## Guiding rules

1. Develop the native GENESIS Transformer and tokenizer; do not disguise calls to
   an external model API as training of GENESIS itself.
2. Keep V1 as the stable research baseline and V2 as experimental until controlled
   held-out results justify promotion.
3. Keep training, validation, test, and independent task benchmark data separate.
4. Track source provenance and declared permissions. Automated metadata checks do
   not independently establish copyright or license legality.
5. Preserve reproducibility: source revision, dataset fingerprint, tokenizer hash,
   random seed, configuration, checkpoint hashes, metrics, and hardware.
6. Never claim model improvement without repeatable measurements on held-out data.

## Phase map

| Phase | Goal | Exit gate | Current position |
|---|---|---|---|
| M0 — Neural Core | Decoder-only Transformer and tokenizer | Forward/loss, causal masking, generation, tokenizer round-trip | Reconstructed and dynamically tested research core |
| M1 — Training Engine | Stable pretraining loop, optimizer, scheduler, checkpoint and resume | Deterministic CPU tests and safe resume | Core training engine implemented |
| M2 — Deep Evolution 2.0 | RoPE, RMSNorm, GQA, SwiGLU, SDPA and KV-cache | Architecture, cache, causality and gradient tests | Experimental V2 implemented; not pretrained |
| M3 — Architecture Integration | Train and infer with both V1 and V2 | Separate checkpoint schemas; strict loading and resume tests | Integration present in saved project snapshot |
| M4 — Data and Evaluation | Intake gate, independent benchmark, controlled experiments, best checkpoints, runner and dashboard | Reviewed corpus plus comparable baseline reports | M4.9 pipeline implemented; corpus still missing |
| M5 — Baseline Learning | Short, measured V1/V2 runs on the same approved corpus | Valid manifest, matching intake receipt, audit, throughput and baseline metrics | M5.1 execution gate integrated; M5.2 replicated statistics implemented; actual runs blocked on corpus |
| M6 — Instruction Learning | Instruction dataset format, supervised fine-tuning and optional preference experiments | Split-safe SFT and instruction benchmark gains | Earlier SFT utilities exist; further controlled evaluation needed |
| M7 — Reasoning and Memory | Tool-assisted verification, provenance-aware memory, retrieval and multi-step task evaluation | Measurable task gains, refusal/robustness tests, no unsupported claims | Arithmetic/code verification and lexical memory components partly prepared |
| M8 — Runtime and Application | Local model runtime, model manager, UI and clear local/external backend selection | End-to-end application tests and model lifecycle checks | Full compatible application source remains incomplete |
| M9 — Optimization | Inference speed, memory, context, batching, quantization and hardware profiles | Benchmarks on target hardware without unacceptable quality loss | Planned |
| M10 — Validation and Release | Quality, privacy, security, safety, documentation and packaging | Release checklist and reproducible release artifacts | Planned |

## Detailed next milestones

### M4.7 — Experiment Runner

- Validate the manifest and dataset audit before creating run directories.
- Build V1 and V2 run configurations from one shared control configuration.
- Record the exact manifest hash and tokenizer/data settings.
- Execute each architecture in its own output directory; do not start either run
  when preflight fails.
- Keep actual execution explicit and foreground; do not claim a background job.

### M4.8 — Evaluation Dashboard

- Show train/validation loss, perplexity, step, throughput, elapsed time and
  checkpoint integrity.
- Display held-out test metrics only after each training run ends.
- Show task benchmark scores by category with suite and checkpoint hashes.
- Distinguish missing metrics from zero scores.

### M4.9 — Baseline Report

- Run the same fixed evaluation protocol for V1 and V2.
- Compare validation loss and independent task benchmark results.
- Do not use held-out test results to tune hyperparameters.
- Decide whether V2 should remain experimental or proceed to further study.

### M5.0 — Dataset Review & Baseline Readiness (implemented; actual corpus blocked)

- `genesis_model/m5_readiness.py` combines the model-source inventory, hardware
  diagnostics, training-config validation, independent-suite validation, manifest
  checks, intake-receipt hash/provenance matching, corpus quality/integrity checks,
  and per-split token-length checks for V1 and V2.
- Manual rights and quality-review attestations are separate explicit flags.
  The tool never claims to independently verify legal permission or source authenticity.
- The current project report is blocked only by the missing real manifest and the
  missing explicit manual rights attestation. The independent suite and runtime
  checks pass; no training is started by this gate.
- `PROJECT_ARCHITECTURE.md` and `ENGINEERING_WORKSTREAMS.md` document the current
  module map and role-based work assignments. No separate agent processes were
  launched; these are engineering work packages, not claims of active agents.
- `controlled_experiment.validate_run_reports` now compares dataset fingerprint,
  runtime device, full shared training configuration, target and actual optimizer
  steps, and tokenizer/manifest hashes. Incomplete runs cannot be compared.
- Root `controlled_experiment.py` is a compatibility entry point to the canonical
  package module rather than a stale duplicate implementation.
- The actual V1/V2 execution runner now calls the M5.0 readiness gate before
  training, including intake receipt hash matching, corpus audits, token-length
  checks, hardware checks and explicit human attestations. A tampered receipt is
  tested to block both model runs.
- On a completed comparison, the experiment runner now creates the JSON/HTML
  dashboard after persisting the completed experiment status.

Run the read-only gate:

```bash
python -m genesis_model.m5_readiness --root . --output artifacts/m5_readiness.json
```

After a human has reviewed permissions and heuristic corpus findings, their
attestations can be recorded explicitly with `--rights-review-confirmed` and
`--quality-review-confirmed`. Those flags are declarations, not legal verification.
A passing gate only supports consideration of a short baseline run; it does not
by itself approve an 11-hour run.


### M5.1 — Short Controlled Baseline (execution gate implemented; actual run blocked)

- The integrated V1/V2 runner now invokes the full M5.0 readiness report using
  the exact shared experiment configuration before either architecture can start.
- A missing or tampered intake receipt blocks both architecture runs.
- The runner records the readiness report, plan and per-architecture preflight.
- Once both runs finish, it evaluates the best checkpoints and creates the
  comparison plus JSON/HTML dashboard. The dashboard is generated after the
  persisted experiment status is `completed`.
- Live workspace result: blocked because the real `data/manifest.json` and human
  permission attestation are absent. Synthetic test fixtures verify software
  integration only; there is no real baseline yet.

### M5.2 — Replicated Seed Comparison (implemented; awaits real baseline runs)

- `genesis_model/replicated_comparison.py` aggregates at least three completed
  paired V1/V2 experiments with distinct seeds.
- It validates identical dataset, tokenizer, benchmark suite, decoding, device,
  and training controls (except the random seed and architecture label).
- It reports mean, sample standard deviation, minimum and maximum for validation
  loss and independent task pass rate. Held-out test loss is descriptive only and
  never used for selection.
- It rejects incomplete runs, duplicate seeds, mismatched controls and internally
  inconsistent task benchmark summaries. It never chooses a winner automatically.

Run after producing three completed experiment roots:

```bash
python -m genesis_model.replicated_comparison \
  --experiment-root artifacts/seed_41 \
  --experiment-root artifacts/seed_42 \
  --experiment-root artifacts/seed_43 \
  --output artifacts/replicated_comparison/report.json
```

### M5 — Measured learning cycle

1. Supply a provenance-reviewed corpus with explicit train/validation/test splits.
2. Run intake, quality, integrity, duplicate, and cross-split leakage checks.
3. Manually review sources and usage permissions.
4. Run a short baseline on hardware that passes measured RAM/disk/throughput checks.
5. Examine loss curves, stability, throughput, memory and best checkpoint recovery.
6. Repeat paired V1/V2 baselines for at least three distinct seeds; inspect mean
   and between-run variance instead of relying on one lucky initialization.
7. Only after the short runs are viable, plan a longer run (including any 11-hour
   experiment) with periodic checkpoints and a tested resume procedure.
8. Evaluate on held-out data and the independent task benchmark without using
   test results for hyperparameter tuning.

### M6 — Instruction and task abilities

- Curate separate instruction examples, not a mixture silently added to pretraining.
- Use response-only loss masking and explicit data splits.
- Evaluate instruction adherence, answer correctness, language, math, code syntax,
  robustness, privacy handling and safe behavior.
- Add preference optimization only after a reliable SFT baseline and suitable
  preference data exist.

### M7 — Reasoning, tools and memory

- Build narrow verifiers for arithmetic and code syntax; never execute untrusted
  model-generated programs as a validation shortcut.
- Keep provenance with retrieved knowledge and distinguish retrieval from learned
  model parameters.
- Test multi-step tasks against deterministic or human-reviewed expected results.
- Measure whether each new module improves accuracy rather than merely adding
  complexity.

### M8–M10 — Application, optimization and release

- Recover or build a version-matched application layer; do not mix unrelated
  desktop project files with the GENESIS model package.
- Add transparent local model management, logs, configuration, safe model loading,
  and explicit resource limits.
- Benchmark target hardware before choosing context sizes, batch sizes or
  quantization.
- Perform privacy, security, safety, regression and license reviews before release.

## Immediate blockers

- No reviewed `data/manifest.json` and no approved train/validation/test corpus are
  present in this working copy.
- The current test environment has CPU-only PyTorch; GPU-specific paths are not
  validated here.
- The active application package is not fully recovered. The M4.6 work is a
  reconstructed model-research working copy, not a claim that the entire GENESIS
  desktop/web application is integrated.

## Current phase status

M4.6 — Best Checkpoint Integration, M4.7 — Experiment Runner, M4.8 — Evaluation
Dashboard, M4.9 — Independent Benchmark Integration and M5.0 — Dataset Readiness
are implemented. M5.1 safeguards are integrated into the execution runner, and
M5.2 replicated-seed statistics are implemented and tested using synthetic
report fixtures. The latest complete suite has 67 passing tests. The live project
readiness check remains blocked by the absent `data/manifest.json` and the lack of
manual rights-review confirmation. Next is to populate and review the real corpus,
run the short baseline, then gather at least three paired V1/V2 seed runs. A longer
11-hour experiment is only considered after the short baseline passes throughput,
memory, stability and checkpoint-recovery checks.

## M5.3 — Extended Training Engine Audit (2026-12-27)

Status: IMPLEMENTED / TESTED for the available research workspace; real-data training remains BLOCKED.

- Restored missing source modules required by the active trainer and experiment runner from the user's available project library into `genesis_model/`.
- Verified imports for `experiment_runner`, `replicated_comparison`, and `m5_readiness`.
- Added resume regression tests: successful extension from one to two optimizer steps; rejection when a recorded best checkpoint is tampered with.
- Verified the trainer's resume checks for dataset fingerprint, device, configuration compatibility, optimizer/scheduler/RNG state, and best-checkpoint SHA-256.
- Full current suite: 60 tests passed, 0 failures; compileall passed.
- Actual M5 readiness remains BLOCKED by missing real `data/manifest.json` and matching reviewed intake receipt. No real training was started.

Next: M5.4 Model Selection Protocol, followed by M5.1 short real-data baseline when the dataset gate passes.


### M5.4 — Model Selection Protocol (2026-12-27)

Status: IMPLEMENTED / UNIT-TESTED; actual model promotion BLOCKED pending real corpus and experiments.

- Added `genesis_model/model_selection.py` for evidence-gated V1/V2 candidate assessment.
- Requires at least three distinct paired seeds, completed run records, human rights-review confirmation, matching M5.2 controls, and verified best-checkpoint bytes/SHA-256 for every architecture and seed.
- Uses mean validation loss as the primary metric and independent benchmark pass rate as a non-regression guardrail (default absolute tolerance 0.02). Held-out test loss is excluded from selection.
- Reports sample standard deviation and explicitly avoids significance claims at the three-seed minimum. Synthetic fixtures/benchmarks are rejected as promotion evidence.
- Selection readiness cannot promote automatically. A separate explicit human approval record (reviewer + reason) is required; the atomic registry preserves the previous model pointer and supports explicit rollback.
- Added tests for approval, rollback, synthetic-data rejection, duplicate seeds, checkpoint tampering and test-loss isolation.
- Real promotion remains blocked because the reviewed corpus and genuine M5.1–M5.3 runs do not exist yet.

Next: complete M5.1 data intake and short baseline on a reviewed corpus; then M5.2 replicated runs and M5.3 extended training. M5.4 can make a real decision only after those evidence gates pass.

### M5.1 — Corpus Preparation (workspace and review workflow prepared; real data blocked)

- Added an intentionally empty `data/catalog.template.json` and split intake folders.
- Added `data/SOURCE_REVIEW_CHECKLIST.md` for source provenance, applicable usage
  terms, human approval, and split isolation.
- Added `M5_1_CORPUS_PREPARATION.md` with current findings and the required next
  steps. No sample text was falsely represented as approved training material.
- Re-ran the live readiness gate: **blocked**, with the dataset manifest and
  human rights-review confirmation still missing. `training_started=false`.
- Full test suite: **65 passed, 0 failed**; compileall passed. These are software
  tests, not a real-data training run.

### M5.1.1 — Corpus Acquisition & Curation (local review tooling implemented; corpus absent)

- Added `genesis_model/corpus_curator.py` to inventory local UTF-8 `.txt`/`.md`
  candidate files without modifying or approving them.
- The review queue records file size, character count, raw and normalized SHA-256,
  duplicate groups, and explicit pending status. Split, source, license and rights
  evidence remain unset until human review.
- Added `data/inbox/README.md` and `tests/test_corpus_curator.py`.
- Verification: 72 tests pass; compileall passes. Current inbox has zero candidate
  documents. Readiness remains blocked by missing `data/manifest.json` and missing
  manual source-terms/rights attestation. No training has started and no weights
  have changed.
- This tool does not fetch data, establish authenticity, determine legal rights,
  assess factual quality, or assign splits. It is only a conservative intake aid.

### M5.1.2 — Corpus Quality & Split Engineering (2026-12-28)

Status: IMPLEMENTED / INTEGRATED / TESTED; real-data readiness remains BLOCKED.

- Added `genesis_model/corpus_audit.py`, combining document quality, language/license distribution, near-duplicate and repeated-paragraph checks.
- Cross-split near-duplicate findings, cross-split repeated paragraphs and truncated pair scans are blocking; other heuristic warnings require explicit human review.
- Integrated the combined audit into the M5 readiness gate and added it to the required module inventory.
- Restored missing modules and tests from the available recovery workspace after the initial live audit found that the active working copy could not import several existing components. Fixed stale package imports and readiness test inventory.
- Added regression tests for clean corpora, cross-split near duplicates, repeated paragraphs, quality warnings, truncated scans and atomic report output.
- See `M5_1_2_CORPUS_QUALITY_SPLIT_ENGINEERING.md` and `artifacts/M5_1_2_TEST_RESULTS.txt`.
- Live readiness remains BLOCKED because `data/manifest.json` and a matching reviewed intake receipt are absent. No real training was started.


### M5.1.3 — Intake Integrity Hardening (2026-12-28)

Status: CODE WRITTEN / INTEGRATED / TESTED / VERIFIED for the available workspace.

- Strengthened dataset intake receipts to schema v2, binding both catalog bytes and generated manifest bytes with SHA-256.
- Updated M5 readiness to reject stale receipts and any post-intake manifest/catalog modification.
- Added regression coverage for manifest metadata tampering, catalog tampering and receipt hash binding.
- Verification: focused intake/readiness suite 13 passed; full suite 81 passed, 0 failed; compileall passed.
- Live inbox inventory found 0 candidate documents. Live readiness remains blocked by absent reviewed `data/manifest.json` and missing explicit rights-review confirmation.
- Hashes provide integrity checks, not proof of legal rights or source authenticity. Receipts are not digitally signed.
- No real training started and no model weights changed.

Exact continuation: obtain and review actual corpus documents, build a schema-v2 intake receipt and manifest, then complete M5.1.4 final corpus approval. M5.1.5 short V1 baseline is not authorized until the readiness gate passes.
