# M5.1.21 — Safe Tensor Schema Export Contract

**Status:** implemented and tested as a deterministic metadata exporter/verifier.

- Added `genesis_model/dual_teacher/architecture_schema.py`.
- Exports strict architecture metadata: model ID, architecture ID, source revision, exporter ID, tensor names, dtypes and shapes.
- Rejects duplicate tensor names, unsupported dtypes, invalid dimensions and malformed entries.
- Uses canonical JSON and deterministic SHA-256 schema hashes with atomic file replacement.
- Verifies schema structure/hash after reload.
- The module accepts metadata from a caller; it does not import GENESIS model code or prove that the declared revision/exporter is authentic. `canonical_source_provenance_verified` remains false.
- Added five tests for export/verification, deterministic hash, tampering, duplicate names and invalid shapes.

## Verification

- Full suite: **149 passed, 0 failed**, with `ResourceWarning` treated as errors.
- `python -m compileall -q genesis_model tests`: passed.
- Test schema is synthetic; no canonical GENESIS model was available to export.
