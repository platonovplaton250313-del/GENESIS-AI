# M5.1.24 — Seed Control & Native Training Reproducibility

**Status:** implemented and regression-tested.

## Changes

- Added `genesis_model/seed_control.py` to centralize Python, NumPy, PyTorch CPU and CUDA seeding where those libraries/devices are present.
- Captures deterministic-algorithm, cuDNN and TF32 policy, source revision hash and training configuration hash.
- Pretraining and SFT now persist RNG state for Python, NumPy, Torch and CUDA (when available) into resumable state.
- Resume checks reject seed/determinism/source/config drift when evidence is present, while legacy checkpoints are marked as legacy rather than silently promoted.
- Source revision calculation rejects symlinked source and duplicate basename ambiguity.

## Verification

- `tests/test_seed_control.py`: 9 tests passed at the isolated stage; the current full suite includes these regressions.
- The full suite subsequently passed with 79 tests after M5.1.25/M5.1.26 additions.
- CPU-only execution verified. CUDA determinism is not verified on this host.

## Limits

Deterministic settings improve reproducibility but do not guarantee bitwise identity across different hardware, driver, framework or kernel implementations. This is not a training quality claim.
