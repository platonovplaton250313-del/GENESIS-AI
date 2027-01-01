# M5.1.27 — Semantic Memory Vector Index

## Implemented

- Added `genesis_model/semantic_memory.py` with exact cosine search using NumPy and an optional FAISS `IndexFlatIP` acceleration backend.
- Embeddings are caller-provided; the module does not claim that GENESIS token embeddings are sentence embeddings.
- Added strict vector validation: 1-D, finite, non-zero, bounded dimension and matching query dimension.
- Added provenance metadata, stable ID validation, content hashes and deterministic tie-breaking.
- Added safe persistence: compressed NPZ arrays opened with `allow_pickle=False`, canonical JSON metadata, SHA-256 file manifest, atomic replacement and symlink rejection.
- Added optional `memory-faiss` project extra.

## Tests

`python -W error::ResourceWarning -m unittest tests.test_semantic_memory -v` — 6 passed. Tests cover cosine ranking, stable ties, save/load, hash tampering, malformed vectors, duplicate IDs, dimension checks and the absent-FAISS guard.

## Limits

- FAISS is not installed and package-index access failed due DNS resolution; FAISS runtime is not verified.
- No sentence embedding encoder has been integrated.
- This is a retrieval data structure, not a learned memory model or evidence of improved reasoning.
