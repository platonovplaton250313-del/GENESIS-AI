# GENESIS AI — Model Training Log

No production training run has been executed. No training on an approved production corpus, no externally verified teacher examples, and no retained model checkpoint are present in this recovered bundle.

## 2026-12-29 — tiny synthetic pipeline smoke test

- Source: original synthetic fixture text, `"abcde " * 300` (temporary file only).
- Architecture: GENESIS V1, character tokenizer, vocabulary 6, block size 16, d_model 32, 4 heads, 1 layer, 13,536 parameters.
- Device: CPU (`torch 2.10.0+cpu`).
- Training config: seed 1729, deterministic algorithms enabled, batch size 4, target 2 steps, learning rate 1e-3.
- Completed optimizer steps: 2.
- Initial training loss: 1.8226299.
- Initial validation loss: 1.8240096.
- Best validation loss after smoke run: 1.7095940.
- Temporary Safetensors inference checkpoint: 55,992 bytes; load verification passed.
- Test/held-out metric: not available in this smoke call; this run was not a registered benchmark.
- Artifacts retained: none; temporary directory was deleted after verification.

**Interpretation:** this verifies the training/export/load path only. The tiny repeated synthetic corpus cannot establish reasoning, mathematics, coding or general language capability. No intelligence-improvement claim is made.

## Other runs

| Run class | Runs | Optimizer steps | Retained checkpoints | Status |
|---|---:|---:|---:|---|
| Production pretraining | 0 | 0 | 0 | Blocked: no approved corpus |
| Production SFT/distillation | 0 | 0 | 0 | Blocked: no approved dataset or live verified teachers |
| Tiny synthetic smoke | 1 | 2 | 0 | Pipeline verification only |


## M5.1.27 retrieval milestone

No model training was run as part of the semantic-memory integration. No optimizer steps, weight changes or checkpoints were produced. The vector memory accepts external embeddings; no embedding model or production memory corpus was added.

## 2026-12-29 — M5.1.28

No training was performed. No optimizer steps occurred. No model weights changed and no checkpoint was created. The temporary randomly initialized checkpoint used by the benchmark integration test existed only inside the test's temporary directory and was deleted at teardown.


## 2026-12-29 — M5.1.28-C

No training was performed. The benchmark/train separation guard was tested with synthetic unit-test manifests only. No optimizer steps, model-weight updates or checkpoints were created.


## M5.1.30 (2026-12-29)

- Training runs: 0. Optimizer steps: 0. New checkpoints: 0. Model-weight changes: none.
- Reason: there is no approved production training corpus or retained base checkpoint in this reconstructed package. The only text files in `data/` belong to the separate evaluation suite/perplexity input.


## 2026-12-29 — M5.1.31 LightEval adapter

- Training runs: 0. Optimizer steps: 0. New checkpoints: 0. Model-weight changes: none.
- Work was limited to evaluation integration, adapter tests and package metadata. No approved production training corpus or retained production checkpoint is present in the workspace.

## M5.1.32 — Synthetic arithmetic LM training

- Model: GENESIS V1, 23,840 parameters, context 64, CPU, deterministic seed 20261229.
- Steps: 600 total optimizer steps.
- Dataset: 900 train / 150 validation / 150 test; separate 90-example held-out text; 40-case exact arithmetic probe.
- Loss: initial validation 5.6482341; best validation 0.8727130; held-out test 0.8817355 (PPL 2.4150874).
- Next-token PPL on independent synthetic text: 283.1453 -> 2.39984.
- Exact arithmetic: 0/40 baseline, 0/40 trained. No demonstrated math accuracy gain.
- Trained checkpoint SHA-256: `fd316798edf3115af33aac132fdaf2902d2c35f6d91d8c20f42dfea65b4ccc7d`.

## M5.1.33 — Initial SFT diagnostic

- 1,200 total optimizer steps, 23,840 parameters, CPU; 900/150/150 instruction examples.
- Exact answer accuracy: 0/40 -> 1/40; paired exact McNemar p=1.0.
- SFT test loss 2.50355; supervised assistant-token PPL 12.22585.
- Independent next-token PPL 2.39984 -> 6.30676.
- Root-cause diagnosis: instruction examples 76–77 tokens exceeded the 64-token model context, truncating the beginning of the prompt in the windows containing the target.
- SFT checkpoint SHA-256: `5a615ad409e8524f795f3b3d72c8bc37b09d21ee1d13ee993b1babb44a56752d`.

## M5.1.34 — Compact-context SFT

- 1,600 total optimizer steps (resumed across multiple sessions), 23,840 parameters, CPU, deterministic seed 20261231.
- Data: 963 train / 118 validation / 119 test, CC0-1.0, operand groups 0–19, operators +,-,*; commutative reverse pairs grouped across splits.
- All prompts fit the full 64-token context (45–49 tokens).
- Final validation loss 1.3940921. Held-out SFT test loss 1.3667240; supervised-token PPL 3.92248.
- Exact answer: baseline 0/119, SFT 8/119 (6.72%); McNemar exact p=0.0078125 (unadjusted). Operation scores: subtraction 8/40; addition 0/40; multiplication 0/39.
- Independent next-token PPL 2.327707 -> 12.910164 (5.5463× higher): substantial regression outside the narrow supervised task distribution.
- Candidate Safetensors SHA-256: `28d5683aec2daa9fa4f5c733ab3c981153737be107c13f1cd05082d95ee9f82d`.
- Status: research-only candidate. No production approval or promotion.



## M5.1.35 — balanced arithmetic SFT with validation-selected checkpoint

- Model: GENESIS V1, 23,840 parameters, block size 64; initialized from the M5.1.34 candidate.
- Data: generated CC0-1.0 instruction set; 450 train / 135 validation / 135 test; balanced +, −, ×; operands 200–249 / 250–274 / 275–299.
- Training: 600 optimizer steps, CPU, PyTorch 2.10.0+cpu, deterministic seed 351354, batch size 8, AdamW learning rate 1e-4, cosine scheduler, warmup20. Persisted metadata confirms 600 completed steps; wrapper timed out before final stdout was returned.
- Best-validation step 250; validation loss 1.8128832649. Final step 600 validation loss 1.8296465338. Test split was not used for checkpoint selection.
- Best-validation test loss 1.8440761830 (PPL 6.32225649) on 135 in-domain examples. Baseline on same test split: loss 4.2577994425 (PPL 70.65433334).
- On the separate exact-triple decontaminated generalization suite: baseline 0/120, candidate 0/120; paired p=1.0. Separate text PPL: 482.39947145 baseline, 488.90765708 candidate. No general arithmetic gain.
- Best checkpoint retained in `.pt` and Safetensors formats; paired inference model weights compared equal. Resume optimizer/RNG state retained separately. Hashes: see `artifacts/M5_1_35_CHECKPOINT_AUDIT.json`.
- This is a narrow synthetic research run only. No production training or checkpoint promotion occurred.


## M5.1.36 — no training performed

- Purpose: diagnose tokenizer vocabulary coverage and context pressure after M5.1.35 failed to generalize to fresh natural-language math prompts.
- Executed optimizer steps: 0.
- Model weights changed: no.
- Checkpoints created: none.
- Reason: train-only CharacterTokenizer had 22 symbols and could not encode the fresh suite; train-only Byte-BPE encoded all prompts but none fit the existing 64-token context (median 111 tokens). A broader licensed corpus and context/compute-matched design are prerequisites for a meaningful training comparison.
