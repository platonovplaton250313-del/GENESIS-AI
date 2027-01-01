# M5.1.19 — Real Checkpoint Intake & Model Identity Verification

**Status:** implemented as a read-only checkpoint integrity intake; model-loader compatibility remains unverified.

- Added `genesis_model/dual_teacher/checkpoint_intake.py`.
- Requires a strict JSON sidecar declaring schema version, model ID, architecture ID, format, SHA-256 and file size.
- Computes the actual checkpoint file hash and size; rejects mismatch, symlink inputs, unsupported extensions and malformed metadata.
- For `.safetensors`, parses only the bounded JSON header (maximum 16 MiB), validates tensor descriptor structure, supported dtype labels, shapes, offsets and overlapping data ranges. It does not allocate tensors or load model weights.
- For `.pt`, `.pth`, `.ckpt` and `.bin`, treats bytes as opaque: verifies size/hash only and never calls `torch.load`, pickle, importlib or executes checkpoint content.
- Output explicitly states that declared model identity is not verified against tensor weights and canonical loader compatibility is not established.
- Added six tests for safetensors header validation, opaque pickle safety, hash tampering, malformed headers, overlapping offsets and size mismatch.

## Verification

- Full suite: **140 passed, 0 failed**, with `ResourceWarning` treated as errors.
- `python -m compileall -q genesis_model tests`: passed.
- Tests use synthetic files only; no actual GENESIS checkpoint was supplied or loaded.
