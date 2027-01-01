# M5.1.20 — Checkpoint-to-Architecture Schema Contract

**Status:** implemented as a metadata-only comparison utility; canonical compatibility remains unestablished.

- Extended safetensors intake to expose validated tensor names, dtypes and shapes from its bounded header parser.
- Added `genesis_model/dual_teacher/checkpoint_schema_compatibility.py` to compare safetensors header metadata with a strict exported architecture-schema JSON.
- Reports missing/unexpected tensor names and dtype/shape mismatches; model/architecture identity mismatches are reported separately.
- Opaque PyTorch pickle-style formats are blocked from schema comparison and are never loaded.
- The comparison does not import GENESIS model code, allocate tensors, load weights or execute a checkpoint.
- A metadata match is only `schema_matches_pending_canonical_loader_review`; it does not prove that the supplied schema originated from canonical source or that a real loader can consume the checkpoint.
- Added four tests for exact metadata match, shape mismatch, identity mismatch and opaque format rejection.

## Verification

- Full suite: **144 passed, 0 failed**, with `ResourceWarning` treated as errors.
- `python -m compileall -q genesis_model tests`: passed.
- Synthetic checkpoint and architecture fixtures only; no real GENESIS architecture schema/checkpoint is available.
