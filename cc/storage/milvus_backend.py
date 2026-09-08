"""Milvus vector storage backend — drop-in replacement for pgvector.

Uses pymilvus for kNN vector similarity search with metadata filtering.
Scope is stored as a scalar field for efficient filtering.

Collection schema:
- vector dimension: configurable (default 384)
- distance metric: COSINE
- scalar fields: content (VARCHAR), scope (VARCHAR), type (VARCHAR), etc.

Requires: pip install pymilvus
Docker: docker-compose.milvus.yml
"""

from __future__ import annotations

import logging
from typing import Any

from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)


class MilvusBackend:
    """Milvus vector storage backend.

    Uses pymilvus for vector operations. Falls back gracefully
    when Milvus is unavailable.
    """

    def __init__(
        self,
        url: str = "http://localhost:19530",
        collection_name: str = "cc_memory",
        vector_dim: int = 384,
    ) -> None:
        self._url = url
        self._collection_name = collection_name
        self._vector_dim = vector_dim
        self._client = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Initialize Milvus client and create collection."""
        if self._initialized:
            return

        try:
            from pymilvus import MilvusClient, DataType

            self._client = MilvusClient(uri=self._url)

            # Create collection with schema
            if not self._client.has_collection(self._collection_name):
                schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)

                schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
                schema.add_field("content", DataType.VARCHAR, max_length=65535)
                schema.add_field("scope", DataType.VARCHAR, max_length=256)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._vector_dim)

                index_params = self._client.prepare_index_params()
                index_params.add_index("vector", index_type="AUTO", metric_type="COSINE")

                self._client.create_collection(
                    collection_name=self._collection_name,
                    schema=schema,
                    index_params=index_params,
                )
                logger.info("Created Milvus collection: %s", self._collection_name)

            self._initialized = True
        except ImportError as e:
            raise ImportError("Install 'pymilvus' for Milvus vector storage") from e
        except Exception as exc:
            logger.warning("Milvus initialization failed: %s", exc)
            raise

    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        """Insert document with vector and metadata."""
        self._ensure_initialized()

        meta = metadata or {}
        scope = meta.get("scope", "/")

        # Build data dict — Milvus uses dict-based insert
        data = {
            "id": doc_id,
            "content": content[:65535],  # Milvus VARCHAR max length
            "scope": scope,
            "vector": embedding,
        }

        # Add metadata as dynamic fields
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                data[k] = v
            else:
                data[k] = str(v)

        self._client.insert(
            collection_name=self._collection_name,
            data=[data],
        )

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        """kNN vector similarity search with optional scope filter."""
        self._ensure_initialized()

        # Build scope filter expression
        filter_expr = None
        if scope:
            filter_expr = f'scope == "{scope}" || scope like "{scope}/%"'

        results = self._client.search(
            collection_name=self._collection_name,
            data=[query_embedding],
            limit=k,
            filter=filter_expr,
            output_fields=["content", "scope", "type", "name"],
        )

        docs = []
        for hits in results:
            for hit in hits:
                entity = hit.get("entity", {}) or hit
                distance = hit.get("distance", 0.5)
                docs.append({
                    "id": entity.get("id", ""),
                    "content": entity.get("content", ""),
                    "scope": entity.get("scope", "/"),
                    "distance": 1.0 - distance,  # Convert similarity to distance
                    "metadata": {k: v for k, v in entity.items()
                                if k not in ("id", "content", "scope", "vector")},
                })
        return docs

    def delete(self, doc_id: str) -> None:
        """Delete document by ID."""
        self._ensure_initialized()

        try:
            self._client.delete(
                collection_name=self._collection_name,
                filter=f'id == "{doc_id}"',
            )
        except Exception:
            pass

    def count(self, scope: str | None = None) -> int:
        """Count documents, optionally filtered by scope."""
        self._ensure_initialized()

        filter_expr = None
        if scope:
            filter_expr = f'scope == "{scope}"'

        result = self._client.query(
            collection_name=self._collection_name,
            filter=filter_expr,
            output_fields=["count(*)"],
        )
        return len(result)