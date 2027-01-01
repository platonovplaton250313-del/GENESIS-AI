"""Provenance-aware vector memory with a NumPy baseline and optional FAISS backend.

Embeddings are supplied by a caller-owned encoder. This module does not pretend
that token embeddings from the language model are semantic sentence embeddings.
Vector artifacts use non-pickle NumPy archives and hash-bound JSON manifests.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_SCHEMA_VERSION = 1
_MAX_DIMENSION = 8192
_MAX_ENTRIES = 1_000_000


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing symlink target: {path.name}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _vector(value: Iterable[float], *, dimension: int | None = None) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("embedding must be a one-dimensional numeric vector") from exc
    if vector.ndim != 1 or not 1 <= vector.size <= _MAX_DIMENSION:
        raise ValueError(f"embedding must be 1D with 1..{_MAX_DIMENSION} values")
    if dimension is not None and vector.size != dimension:
        raise ValueError(f"embedding dimension mismatch: expected {dimension}, got {vector.size}")
    if not np.isfinite(vector).all():
        raise ValueError("embedding contains NaN or infinity")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("embedding must have non-zero finite norm")
    return np.ascontiguousarray(vector / norm, dtype=np.float32)


class SemanticMemoryIndex:
    """Exact cosine-similarity search over caller-provided embeddings.

    `backend="numpy"` works with core dependencies. `backend="faiss"` uses
    FAISS IndexFlatIP when installed. FAISS is an optional acceleration only;
    it does not supply or train an embedding model.
    """

    def __init__(self, dimension: int, *, backend: str = "numpy") -> None:
        if type(dimension) is not int or not 1 <= dimension <= _MAX_DIMENSION:
            raise ValueError("dimension must be an integer in the supported range")
        if backend not in {"numpy", "faiss"}:
            raise ValueError("backend must be 'numpy' or 'faiss'")
        self.dimension = dimension
        self.backend = backend
        self._vectors = np.empty((0, dimension), dtype=np.float32)
        self._entries: list[dict[str, Any]] = []
        self._faiss_index = None
        if backend == "faiss":
            try:
                import faiss  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("FAISS backend requested but faiss-cpu/faiss is not installed") from exc
            self._faiss_module = faiss
            self._faiss_index = faiss.IndexFlatIP(dimension)
        else:
            self._faiss_module = None

    def add(self, entry_id: str, content: str, embedding: Iterable[float], *,
            source: str, tags: list[str] | None = None) -> dict[str, Any]:
        if not isinstance(entry_id, str) or not entry_id.strip() or len(entry_id) > 256:
            raise ValueError("entry_id must be a non-empty string up to 256 characters")
        if any(item["id"] == entry_id for item in self._entries):
            raise ValueError("duplicate entry_id")
        if not isinstance(content, str) or not content.strip() or len(content) > 200_000:
            raise ValueError("content must be non-empty and at most 200000 characters")
        if not isinstance(source, str) or not source.strip() or len(source) > 2048:
            raise ValueError("source must be non-empty provenance text")
        normalized_tags = sorted({str(tag).strip() for tag in (tags or []) if str(tag).strip()})
        if len(normalized_tags) > 32 or any(len(tag) > 64 for tag in normalized_tags):
            raise ValueError("too many or oversized tags")
        if len(self._entries) >= _MAX_ENTRIES:
            raise ValueError("semantic memory entry limit reached")
        vector = _vector(embedding, dimension=self.dimension)
        normalized_content = " ".join(content.split())
        content_hash = _sha256(normalized_content.encode("utf-8"))
        self._entries.append({
            "id": entry_id,
            "content": normalized_content,
            "source": source.strip(),
            "tags": normalized_tags,
            "content_sha256": content_hash,
        })
        self._vectors = np.vstack((self._vectors, vector.reshape(1, -1)))
        if self._faiss_index is not None:
            self._faiss_index.add(vector.reshape(1, -1))
        return {"id": entry_id, "position": len(self._entries) - 1, "content_sha256": content_hash}

    def search(self, embedding: Iterable[float], *, top_k: int = 5) -> list[dict[str, Any]]:
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100")
        if not self._entries:
            return []
        query = _vector(embedding, dimension=self.dimension)
        count = min(top_k, len(self._entries))
        if self._faiss_index is not None:
            scores, positions = self._faiss_index.search(query.reshape(1, -1), count)
            scored = [(float(score), int(position)) for score, position in zip(scores[0], positions[0]) if position >= 0]
        else:
            scores = self._vectors @ query
            scored = [(float(score), position) for position, score in enumerate(scores)]
        scored.sort(key=lambda pair: (-pair[0], self._entries[pair[1]]["id"]))
        return [{**self._entries[position], "score": round(score, 7)} for score, position in scored[:count]]

    def save(self, base_path: str | Path) -> dict[str, Any]:
        base = Path(base_path)
        if base.is_symlink():
            raise ValueError("refusing symlink base path")
        base.parent.mkdir(parents=True, exist_ok=True)
        vectors_path = base.with_suffix(".vectors.npz")
        metadata_path = base.with_suffix(".metadata.json")
        manifest_path = base.with_suffix(".manifest.json")
        if any(path.is_symlink() for path in (vectors_path, metadata_path, manifest_path)):
            raise ValueError("refusing symlink artifact path")
        with tempfile.NamedTemporaryFile(prefix="genesis-vectors-", suffix=".npz", dir=base.parent, delete=False) as handle:
            temp_vectors = Path(handle.name)
        try:
            np.savez_compressed(temp_vectors, vectors=self._vectors.astype(np.float32, copy=False))
            vector_bytes = temp_vectors.read_bytes()
            _atomic_write(vectors_path, vector_bytes)
        finally:
            temp_vectors.unlink(missing_ok=True)
        metadata_bytes = _canonical({"schema_version": _SCHEMA_VERSION, "dimension": self.dimension, "entries": self._entries})
        _atomic_write(metadata_path, metadata_bytes)
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "dimension": self.dimension,
            "count": len(self._entries),
            "vectors_sha256": _sha256(vector_bytes),
            "metadata_sha256": _sha256(metadata_bytes),
        }
        manifest["manifest_sha256"] = _sha256(_canonical(manifest))
        _atomic_write(manifest_path, _canonical(manifest))
        return {"count": len(self._entries), "dimension": self.dimension,
                "manifest_sha256": manifest["manifest_sha256"],
                "paths": {"vectors": str(vectors_path), "metadata": str(metadata_path), "manifest": str(manifest_path)}}

    @classmethod
    def load(cls, base_path: str | Path, *, backend: str = "numpy") -> "SemanticMemoryIndex":
        base = Path(base_path)
        vectors_path = base.with_suffix(".vectors.npz")
        metadata_path = base.with_suffix(".metadata.json")
        manifest_path = base.with_suffix(".manifest.json")
        if any(path.is_symlink() for path in (base, vectors_path, metadata_path, manifest_path)):
            raise ValueError("refusing symlink semantic memory artifacts")
        manifest_bytes = manifest_path.read_bytes()
        metadata_bytes = metadata_path.read_bytes()
        vector_bytes = vectors_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        expected_hash = manifest.pop("manifest_sha256", None)
        if manifest.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("unsupported semantic memory schema")
        if expected_hash != _sha256(_canonical(manifest)):
            raise ValueError("semantic memory manifest hash mismatch")
        if manifest.get("metadata_sha256") != _sha256(metadata_bytes) or manifest.get("vectors_sha256") != _sha256(vector_bytes):
            raise ValueError("semantic memory artifact hash mismatch")
        metadata = json.loads(metadata_bytes)
        dimension = metadata.get("dimension")
        entries = metadata.get("entries")
        if metadata.get("schema_version") != _SCHEMA_VERSION or dimension != manifest.get("dimension"):
            raise ValueError("semantic memory metadata mismatch")
        if not isinstance(entries, list) or len(entries) != manifest.get("count") or len(entries) > _MAX_ENTRIES:
            raise ValueError("semantic memory entry count mismatch")
        seen_ids: set[str] = set()
        for item in entries:
            if not isinstance(item, dict) or set(item) != {"id", "content", "source", "tags", "content_sha256"}:
                raise ValueError("malformed semantic memory entry")
            entry_id = item["id"]
            content = item["content"]
            source = item["source"]
            tags = item["tags"]
            if not isinstance(entry_id, str) or not entry_id.strip() or entry_id in seen_ids:
                raise ValueError("duplicate or invalid semantic memory entry id")
            if not isinstance(content, str) or not content.strip() or not isinstance(source, str) or not source.strip():
                raise ValueError("invalid semantic memory entry content or provenance")
            if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
                raise ValueError("invalid semantic memory tags")
            if item["content_sha256"] != _sha256(content.encode("utf-8")):
                raise ValueError("semantic memory content hash mismatch")
            seen_ids.add(entry_id)
        with np.load(vectors_path, allow_pickle=False) as archive:
            if set(archive.files) != {"vectors"}:
                raise ValueError("unexpected semantic memory array members")
            vectors = np.asarray(archive["vectors"], dtype=np.float32)
        if vectors.shape != (len(entries), dimension) or not np.isfinite(vectors).all():
            raise ValueError("semantic memory vector shape or values invalid")
        norms = np.linalg.norm(vectors, axis=1)
        if len(norms) and not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("semantic memory vectors are not normalized")
        instance = cls(dimension, backend=backend)
        instance._entries = entries
        instance._vectors = np.ascontiguousarray(vectors)
        if instance._faiss_index is not None and len(entries):
            instance._faiss_index.add(instance._vectors)
        return instance

    def __len__(self) -> int:
        return len(self._entries)
