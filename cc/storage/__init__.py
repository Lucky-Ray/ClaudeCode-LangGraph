"""Vector storage and embedding cache for CC RAG system.

PgVectorBackend: PostgreSQL + pgvector (primary, same DB as sessions)
ESVectorBackend: Elasticsearch (DEPRECATED — full-text search now via keyword.py)
ChromaVectorBackend: ChromaDB (fallback for CI/testing, no Docker)
QdrantBackend: Qdrant (alternative for high-concurrency scenarios)
MilvusBackend: Milvus (alternative for large-scale deployments)
EmbeddingCache: LRU + SQLite two-tier cache for embedding dedup
EmbeddingQueue: Async batch embedding queue (5-10x faster than single-item)

create_vector_backend(cfg): Factory that selects backend by config.vector_backend
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cc.config import CCConfig

from cc.storage.vector_backend import (
    VectorStorageBackend,
    PgVectorBackend,
    ESVectorBackend,
    ChromaVectorBackend,
)
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.embedding_queue import EmbeddingQueue, get_embedding_queue, set_embedding_queue


def create_vector_backend(cfg: CCConfig) -> VectorStorageBackend:
    """Create vector storage backend based on configuration.

    Selects backend by cfg.vector_backend (env: CC_VECTOR_BACKEND):
    - "pgvector": PgVectorBackend (primary, same DB as sessions)
    - "chroma": ChromaVectorBackend (CI/testing fallback)
    - "qdrant": QdrantBackend (high-concurrency)
    - "milvus": MilvusBackend (large-scale)

    Falls back to ChromaVectorBackend if the selected backend fails to initialize.
    """
    backend_type = getattr(cfg, "vector_backend", "chroma")

    if backend_type == "pgvector":
        try:
            return PgVectorBackend(url=cfg.sql_url)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("PgVectorBackend init failed, falling back to Chroma: %s", exc)
            return ChromaVectorBackend()

    elif backend_type == "qdrant":
        try:
            from cc.storage.qdrant_backend import QdrantBackend
            qdrant_url = getattr(cfg, "qdrant_url", "http://localhost:6333")
            return QdrantBackend(url=qdrant_url)
        except ImportError as exc:
            import logging
            logging.getLogger(__name__).warning("qdrant-client not installed, falling back to Chroma: %s", exc)
            return ChromaVectorBackend()
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Qdrant init failed, falling back to Chroma: %s", exc)
            return ChromaVectorBackend()

    elif backend_type == "milvus":
        try:
            from cc.storage.milvus_backend import MilvusBackend
            milvus_url = getattr(cfg, "milvus_url", "http://localhost:19530")
            return MilvusBackend(url=milvus_url)
        except ImportError as exc:
            import logging
            logging.getLogger(__name__).warning("pymilvus not installed, falling back to Chroma: %s", exc)
            return ChromaVectorBackend()
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Milvus init failed, falling back to Chroma: %s", exc)
            return ChromaVectorBackend()

    else:
        # Default: ChromaDB (always works, no external deps)
        return ChromaVectorBackend()


__all__ = [
    "VectorStorageBackend",
    "PgVectorBackend",
    "ESVectorBackend",
    "ChromaVectorBackend",
    "QdrantBackend",
    "MilvusBackend",
    "EmbeddingCache",
    "EmbeddingQueue",
    "get_embedding_queue",
    "set_embedding_queue",
    "create_vector_backend",
]