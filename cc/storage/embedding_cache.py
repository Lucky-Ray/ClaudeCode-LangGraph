"""Embedding cache — avoid re-embedding the same text.

Inspired by NooS EmbeddingHelper (multi-path embedder), but uses
a simple LRU + SQLite approach:
- LRU memory cache (fast, volatile)
- SQLite persistent cache (survives restarts)

Supports multiple embedding providers:
- sentence-transformers (default, local, no API key needed)
- OpenAI-compatible API (remote, requires API key)
- Custom function (injectable, for testing)

Why caching matters:
  Embedding the same text repeatedly (e.g., saving same memory on
  every session save) wastes API calls and latency. The cache avoids
  this by storing text→embedding mappings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Two-tier embedding cache: LRU memory + SQLite disk.

    Usage:
        cache = EmbeddingCache()
        embedding = await cache.embed("some text")
        # Second call with same text → cache hit (no API call)
    """

    def __init__(
        self,
        max_memory_entries: int = 1000,
        db_path: Path | str | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        embed_fn_async: Callable[[str], Any] | None = None,
    ) -> None:
        self._max_memory = max_memory_entries
        self._lru: OrderedDict[str, list[float]] = OrderedDict()
        self._db_path = Path(db_path) if db_path else None
        self._embed_fn = embed_fn
        self._embed_fn_async = embed_fn_async
        self._db_conn: sqlite3.Connection | None = None

        if self._db_path:
            self._db_conn = sqlite3.connect(str(self._db_path))
            self._db_conn.execute("""
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    text_hash TEXT PRIMARY KEY,
                    text_preview TEXT,
                    embedding_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._db_conn.commit()

    def _hash(self, text: str) -> str:
        """Hash text for cache key (SHA256, collision-resistant)."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> list[float] | None:
        """Look up embedding in cache (LRU first, then SQLite)."""
        key = self._hash(text)

        # LRU hit
        if key in self._lru:
            self._lru.move_to_end(key)  # refresh LRU position
            return self._lru[key]

        # SQLite hit
        if self._db_conn:
            row = self._db_conn.execute(
                "SELECT embedding_json FROM embedding_cache WHERE text_hash = ?",
                (key,),
            ).fetchone()
            if row:
                embedding = json.loads(row[0])
                self._lru[key] = embedding  # populate LRU
                return embedding

        return None

    def put(self, text: str, embedding: list[float]) -> None:
        """Store embedding in both LRU and SQLite."""
        key = self._hash(text)

        # LRU store
        self._lru[key] = embedding
        self._lru.move_to_end(key)

        # Evict oldest if over capacity
        while len(self._lru) > self._max_memory:
            self._lru.popitem(last=False)

        # SQLite store
        if self._db_conn:
            preview = text[:200] if len(text) > 200 else text
            self._db_conn.execute(
                "INSERT OR REPLACE INTO embedding_cache (text_hash, text_preview, embedding_json) VALUES (?, ?, ?)",
                (key, preview, json.dumps(embedding)),
            )
            self._db_conn.commit()

    async def embed(self, text: str) -> list[float]:
        """Embed text, using cache if available.

        Order: cache lookup → async embed_fn → sentence-transformers → error
        """
        cached = self.get(text)
        if cached is not None:
            return cached

        # Try async embed function first
        if self._embed_fn_async is not None:
            result = await self._embed_fn_async(text)
            if isinstance(result, list):
                self.put(text, result)
                return result

        # Try sync embed function
        if self._embed_fn is not None:
            result = self._embed_fn(text)
            if isinstance(result, list):
                self.put(text, result)
                return result

        # Try sentence-transformers (lazy import)
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embedding = model.encode(text).tolist()
            self.put(text, embedding)
            return embedding
        except ImportError:
            logger.warning("No embedding function available. Install sentence-transformers.")
            # Return a zero vector as fallback (not useful for search, but won't crash)
            return [0.0] * 384  # all-MiniLM-L6-v2 dimension

    def clear(self) -> None:
        """Clear both LRU and SQLite caches."""
        self._lru.clear()
        if self._db_conn:
            self._db_conn.execute("DELETE FROM embedding_cache")
            self._db_conn.commit()

    def close(self) -> None:
        """Close SQLite connection."""
        if self._db_conn:
            self._db_conn.close()
            self._db_conn = None