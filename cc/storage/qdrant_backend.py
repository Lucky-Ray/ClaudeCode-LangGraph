"""Qdrant vector storage backend — drop-in replacement for pgvector.

Uses Qdrant client for kNN vector similarity search with payload filtering.
Scope is stored as payload metadata for efficient filtering.

Collection schema:
- vector dimension: configurable (default 384)
- distance: Cosine
- payload: scope, scope_parts, scope_depth, type, name, source, metadata

Requires: pip install qdrant-client
Docker: docker-compose.qdrant.yml
"""

from __future__ import annotations

import logging
from typing import Any

from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)


class QdrantBackend:
    """Qdrant vector storage backend.

    Uses qdrant-client for vector operations. Falls back gracefully
    when Qdrant is unavailable.
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "cc_memory",
        vector_dim: int = 384,
        api_key: str | None = None,
    ) -> None:
        self._url = url
        self._collection_name = collection_name
        self._vector_dim = vector_dim
        self._api_key = api_key
        self._client = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Initialize Qdrant client and create collection."""
        if self._initialized:
            return

        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            if self._api_key:
                self._client = QdrantClient(url=self._url, api_key=self._api_key)
            else:
                self._client = QdrantClient(url=self._url)

            # Create collection if not exists
            collections = self._client.get_collections().collections
            if not any(c.name == self._collection_name for c in collections):
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_dim,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info("Created Qdrant collection: %s", self._collection_name)

            self._initialized = True
        except ImportError as e:
            raise ImportError("Install 'qdrant-client' for Qdrant vector storage") from e
        except Exception as exc:
            logger.warning("Qdrant initialization failed: %s", exc)
            raise

    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        """Upsert document with vector and payload."""
        self._ensure_initialized()

        from qdrant_client.models import PointStruct

        meta = metadata or {}
        scope = meta.get("scope", "/")

        # Build payload with scope metadata
        from cc.storage.vector_backend import _decompose_scope
        parts, depth = _decompose_scope(scope)

        payload = {
            "content": content,
            "scope": scope,
            "scope_parts": parts,
            "scope_depth": depth,
            **meta,
        }

        # Flatten metadata for Qdrant payload (must be flat dict of primitives)
        clean_payload: dict[str, Any] = {}
        for k, v in payload.items():
            if isinstance(v, (str, int, float, bool)):
                clean_payload[k] = v
            elif isinstance(v, list):
                clean_payload[k] = [str(item) for item in v]
            else:
                clean_payload[k] = str(v)

        self._client.upsert(
            collection_name=self._collection_name,
            points=[PointStruct(
                id=doc_id,
                vector=embedding,
                payload=clean_payload,
            )],
        )

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        """kNN vector similarity search with optional scope filter."""
        self._ensure_initialized()

        from qdrant_client.models import SearchRequest, Filter, FieldCondition, MatchValue, MatchAny

        # Build scope filter: exact match OR any scope_parts prefix
        query_filter = None
        if scope:
            query_filter = Filter(
                should=[
                    FieldCondition(key="scope", match=MatchValue(value=scope)),
                    # Prefix match via scope_parts containing the scope
                    FieldCondition(key="scope_parts", match=MatchAny(any=[scope])),
                ]
            )

        results = self._client.search(
            collection_name=self._collection_name,
            query_vector=query_embedding,
            limit=k,
            query_filter=query_filter,
        )

        docs = []
        for point in results:
            payload = point.payload or {}
            docs.append({
                "id": point.id,
                "content": payload.get("content", ""),
                "scope": payload.get("scope", "/"),
                "distance": 1.0 - point.score,  # Qdrant returns similarity (score)
                "metadata": {k: v for k, v in payload.items()
                            if k not in ("content", "scope", "scope_parts", "scope_depth")},
            })
        return docs

    def delete(self, doc_id: str) -> None:
        """Delete document by ID."""
        self._ensure_initialized()

        from qdrant_client.models import PointIdsList

        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=PointIdsList(points=[doc_id]),
            )
        except Exception:
            pass

    def count(self, scope: str | None = None) -> int:
        """Count documents, optionally filtered by scope."""
        self._ensure_initialized()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        query_filter = None
        if scope:
            query_filter = Filter(
                must=[FieldCondition(key="scope", match=MatchValue(value=scope))]
            )

        result = self._client.count(
            collection_name=self._collection_name,
            count_filter=query_filter,
        )
        return result.count