"""Conversation indexer — unified interface for indexing turns and summaries to vector storage.

Replaces the ES-based indexing (cc/cache/es_client.py) with vector-based indexing
using the EmbeddingQueue (Batch 36) for batch embedding. Compact summaries and
conversation turns are now indexed to pgvector (or Qdrant/Milvus) instead of ES.

This eliminates the need for a separate Elasticsearch container (512MB+ RAM),
unifying all search under one vector engine.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)


class ConversationIndexer:
    """Unified conversation indexing interface — replaces ES-based indexing.

    Batch 36 completed EmbeddingQueue. This indexer uses queue.put() for
    non-blocking batch embedding. When queue is unavailable, falls back to
    direct embed+save (slower but correct).
    """

    def __init__(
        self,
        vector_backend: VectorStorageBackend,
        embedding_cache: EmbeddingCache,
    ) -> None:
        self._backend = vector_backend
        self._embed = embedding_cache

    def _doc_id(self, session_id: str, turn_index: int, role: str) -> str:
        return hashlib.sha256(
            f"{session_id}:{turn_index}:{role}".encode()
        ).hexdigest()[:16]

    async def index_turn(
        self,
        session_id: str,
        turn_index: int,
        role: str,
        content: str,
        scope: str,
        tools_used: list[str] | None = None,
    ) -> None:
        """Index a conversation turn (user/assistant) to vector storage.

        Uses EmbeddingQueue when available for non-blocking batch embedding.
        Falls back to direct embed+save when queue is not started.
        """
        try:
            from cc.storage.embedding_queue import get_embedding_queue

            queue = get_embedding_queue()
            if queue is not None and queue._running:
                metadata: dict[str, Any] = {
                    "session_id": session_id,
                    "turn_index": turn_index,
                    "role": role,
                    "tools_used": tools_used or [],
                }
                await queue.put(
                    text=content[:5000],
                    doc_id=self._doc_id(session_id, turn_index, role),
                    scope=scope,
                    type="turn",
                    metadata=metadata,
                )
                return

            # Fallback: direct embed+save (synchronous, slower)
            embedding = await self._embed.embed(content[:5000])
            if hasattr(self._backend, "save_async"):
                await self._backend.save_async(
                    doc_id=self._doc_id(session_id, turn_index, role),
                    content=content[:5000],
                    embedding=embedding,
                    metadata={
                        "scope": scope, "type": "turn",
                        "session_id": session_id, "turn_index": turn_index,
                        "role": role, "tools_used": tools_used or [],
                    },
                )
            else:
                self._backend.save(
                    doc_id=self._doc_id(session_id, turn_index, role),
                    content=content[:5000],
                    embedding=embedding,
                    metadata={
                        "scope": scope, "type": "turn",
                        "session_id": session_id, "turn_index": turn_index,
                        "role": role, "tools_used": tools_used or [],
                    },
                )
        except Exception as exc:
            logger.debug("index_turn failed: %s", exc)

    async def index_summary(
        self,
        session_id: str,
        summary: str,
        scope: str,
    ) -> None:
        """Index a compact summary to vector storage.

        Compact summaries are meta-turns (turn_index=-1) that capture the
        essential information from older conversation history.
        """
        try:
            from cc.storage.embedding_queue import get_embedding_queue

            queue = get_embedding_queue()
            if queue is not None and queue._running:
                await queue.put(
                    text=summary,
                    doc_id=self._doc_id(session_id, -1, "compact_summary"),
                    scope=scope,
                    type="compact_summary",
                    metadata={"session_id": session_id},
                )
                return

            # Fallback: direct embed+save
            embedding = await self._embed.embed(summary)
            if hasattr(self._backend, "save_async"):
                await self._backend.save_async(
                    doc_id=self._doc_id(session_id, -1, "compact_summary"),
                    content=summary,
                    embedding=embedding,
                    metadata={
                        "scope": scope, "type": "compact_summary",
                        "session_id": session_id,
                    },
                )
            else:
                self._backend.save(
                    doc_id=self._doc_id(session_id, -1, "compact_summary"),
                    content=summary,
                    embedding=embedding,
                    metadata={
                        "scope": scope, "type": "compact_summary",
                        "session_id": session_id,
                    },
                )
        except Exception as exc:
            logger.debug("index_summary failed: %s", exc)