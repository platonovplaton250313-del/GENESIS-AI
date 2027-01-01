# M5.1.25 — Safetensors Inference Checkpoint Integration

**Status:** implemented and regression-tested.

## Changes

- Added `genesis_model/safe_checkpoint.py` to save/load native GENESIS v1/v2 inference weights as tensor-only Safetensors with canonical architecture metadata.
- Training and SFT emit `.safetensors` inference companions alongside the existing `.pt` checkpoint/resume state.
- `genesis_model/inference.py` loads both Safetensors and legacy `.pt` inference checkpoints.
- Strict architecture metadata validation, exact state-dict loading, symlink rejection, temporary-file save and atomic replacement are used.
- Tied embedding/lm-head weights in experimental V2 are handled via Safetensors `save_model`/`load_model`.
- Optimizer, RNG and scheduler state remain in a separate PyTorch resume artifact; the tensor-only format is not used as a substitute for resumable training state.

## Verification

- V1 round-trip preserved logits.
- V2 tied-weight round-trip preserved logits.
- Malformed metadata, unsupported format, config mismatch and symlink tests reject safely.
- Inference loader accepts Safetensors.
- Safetensors-specific suite: 7 tests passed; the current complete suite includes all these cases.

## Controlled smoke run

A two-step CPU-only smoke run on the synthetic six-character string `abcde ` repeated 300 times completed and exported a 55,992-byte temporary Safetensors artifact which was loaded successfully. Initial training loss was 1.82263; initial validation loss 1.82401; best validation loss after two steps 1.70959. The temporary directory was removed. These values validate pipeline mechanics only; this tiny synthetic corpus does not support capability or generalization claims, and no checkpoint was retained.
