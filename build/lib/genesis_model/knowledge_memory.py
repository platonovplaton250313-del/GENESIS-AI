"""Local provenance-aware lexical memory for GENESIS experiments.

This is a deterministic SQLite retrieval layer, not an embedding model or a
substitute for the transformer's learned parameters. It never accesses network
resources and stores explicit source metadata with every record.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


class KnowledgeMemory:
    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS memory_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                source_type TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL UNIQUE,
                created_at REAL NOT NULL,
                expires_at REAL
            )""")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_memory_created ON memory_entries(created_at)")

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return {token.casefold() for token in _TOKEN_RE.findall(value) if len(token) > 1}

    def add(self, content: str, *, source: str, source_type: str,
            tags: list[str] | None = None, expires_at: float | None = None) -> dict[str, Any]:
        if not isinstance(content, str) or not content.strip() or len(content) > 200_000:
            raise ValueError("content must be non-empty and at most 200000 characters")
        if not isinstance(source, str) or not source.strip() or len(source) > 2048:
            raise ValueError("source must be a non-empty provenance description")
        if not isinstance(source_type, str) or not source_type.strip() or len(source_type) > 64:
            raise ValueError("source_type must be a short non-empty label")
        normalized_tags = sorted({str(tag).strip() for tag in (tags or []) if str(tag).strip()})
        if len(normalized_tags) > 32 or any(len(tag) > 64 for tag in normalized_tags):
            raise ValueError("too many or oversized tags")
        if expires_at is not None and (not isinstance(expires_at, (int, float)) or expires_at <= time.time()):
            raise ValueError("expires_at must be a future Unix timestamp")
        normalized = " ".join(content.split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        created = time.time()
        with self._connection() as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO memory_entries(content, source, source_type, tags_json, content_sha256, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (normalized, source.strip(), source_type.strip(), json.dumps(normalized_tags), digest, created, expires_at),
                )
                entry_id = cursor.lastrowid
                status = "inserted"
            except sqlite3.IntegrityError:
                row = connection.execute("SELECT id FROM memory_entries WHERE content_sha256 = ?", (digest,)).fetchone()
                entry_id = int(row["id"])
                status = "duplicate"
        return {"id": entry_id, "status": status, "content_sha256": digest}

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 2048:
            raise ValueError("query must be non-empty and at most 2048 characters")
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("limit must be an integer between 1 and 50")
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []
        now = time.time()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memory_entries WHERE expires_at IS NULL OR expires_at > ?", (now,)
            ).fetchall()
        scored = []
        for row in rows:
            content_tokens = self._tokens(row["content"])
            tag_tokens = self._tokens(" ".join(json.loads(row["tags_json"])))
            source_tokens = self._tokens(row["source"])
            overlap = len(query_tokens & content_tokens)
            tag_overlap = len(query_tokens & tag_tokens)
            source_overlap = len(query_tokens & source_tokens)
            if overlap == 0 and tag_overlap == 0 and source_overlap == 0:
                continue
            coverage = overlap / len(query_tokens)
            score = coverage + 0.25 * tag_overlap + 0.05 * source_overlap
            age_days = max(0.0, (now - row["created_at"]) / 86400.0)
            score *= 1.0 / (1.0 + age_days / 365.0)
            scored.append((score, row))
        scored.sort(key=lambda pair: (pair[0], pair[1]["created_at"]), reverse=True)
        return [{
            "id": int(row["id"]), "content": row["content"], "source": row["source"],
            "source_type": row["source_type"], "tags": json.loads(row["tags_json"]),
            "created_at": row["created_at"], "score": round(score, 6),
            "content_sha256": row["content_sha256"],
        } for score, row in scored[:limit]]

    def delete(self, entry_id: int) -> bool:
        if type(entry_id) is not int or entry_id < 1:
            raise ValueError("entry_id must be a positive integer")
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            return cursor.rowcount > 0

    def count(self) -> int:
        with self._connection() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM memory_entries WHERE expires_at IS NULL OR expires_at > ?",
                                     (time.time(),)).fetchone()
            return int(row["total"])
