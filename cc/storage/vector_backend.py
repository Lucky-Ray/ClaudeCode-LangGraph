"""Vector storage backends — pgvector (PostgreSQL) + Elasticsearch + ChromaDB fallback.

pgvector is the PRIMARY backend — uses your PostgreSQL docker container
(cc_postgres) with pgvector extension for kNN similarity search.
Same database that handles sessions/messages/pending_feedback.

Elasticsearch (cc_elasticsearch) handles full-text search separately.

ChromaVectorBackend is a pure fallback for CI/testing (no Docker needed).

Middleware responsibilities:
  PostgreSQL + pgvector → structured data + vector memory retrieval
  Elasticsearch         → full-text search + complex aggregations
  Redis                 → short-term cache + conversation context
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class VectorStorageBackend(Protocol):
    """Protocol for vector storage operations."""

    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        ...

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        ...

    def delete(self, doc_id: str) -> None:
        ...

    def count(self, scope: str | None = None) -> int:
        ...


def _decompose_scope(scope: str) -> tuple[list[str], int]:
    """Decompose scope into hierarchical parts (NooS pattern).

    "/customers/acme" → ["/", "/customers", "/customers/acme"], depth=2
    """
    s = scope.strip().rstrip("/")
    parts: list[str] = ["/"]
    if s and s != "/":
        acc = ""
        for seg in s.lstrip("/").split("/"):
            acc += "/" + seg
            parts.append(acc)
    return parts, len(parts) - 1


class PgVectorBackend:
    """PostgreSQL + pgvector vector storage backend.

    Uses the same cc_postgres Docker container that hosts session data.
    Vector column uses pgvector's cosine distance operator (<=>).

    URL: postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory

    Requires pgvector extension to be enabled:
      docker exec -it cc_postgres psql -U postgres -d cc_memory -c "CREATE EXTENSION IF NOT EXISTS vector;"
    """

    def __init__(
        self,
        url: str = "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory",
        vector_dim: int = 384,
    ) -> None:
        self._url = url
        self._vector_dim = vector_dim
        self._engine = None
        self._session_factory = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Lazy-initialize SQLAlchemy async engine + create vector table."""
        if self._initialized:
            return

        from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
        from sqlalchemy import text

        self._engine = create_async_engine(self._url, echo=False)
        self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)

        # Create table with pgvector column (runs in sync context via begin())
        async def _create_table():
            from sqlalchemy.ext.asyncio import AsyncEngine
            async with self._engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                await conn.execute(text(
                    "CREATE TABLE IF NOT EXISTS vector_memory ("
                    "  id TEXT PRIMARY KEY,"
                    "  content TEXT NOT NULL,"
                    "  scope TEXT DEFAULT '/',"
                    "  scope_parts TEXT[] DEFAULT ARRAY['/'],"
                    "  scope_depth INTEGER DEFAULT 0,"
                    f"  embedding vector({self._vector_dim}),"
                    "  metadata JSONB DEFAULT '{}',"
                    "  created_at TIMESTAMP DEFAULT NOW()"
                    ")"
                ))

        # We can't run async here in a sync method, so defer to first async call
        self._needs_table_creation = True
        self._initialized = True

    async def _ensure_table(self) -> None:
        """Create vector table if not exists (async)."""
        from sqlalchemy import text

        if not hasattr(self, '_needs_table_creation') or not self._needs_table_creation:
            return

        async with self._engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text(
                "CREATE TABLE IF NOT EXISTS vector_memory ("
                "  id TEXT PRIMARY KEY,"
                "  content TEXT NOT NULL,"
                "  scope TEXT DEFAULT '/',"
                "  scope_parts TEXT[] DEFAULT ARRAY['/'],"
                "  scope_depth INTEGER DEFAULT 0,"
                f"  embedding vector({self._vector_dim}),"
                "  metadata JSONB DEFAULT '{}',"
                "  created_at TIMESTAMP DEFAULT NOW()"
                ")"
            ))

        self._needs_table_creation = False

    async def save_async(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        """Async save document with embedding and scope metadata."""
        self._ensure_initialized()
        await self._ensure_table()

        from sqlalchemy import text
        import json

        meta = metadata or {}
        scope = meta.get("scope", "/")
        parts, depth = _decompose_scope(scope)

        async with self._session_factory() as session:
            # Upsert: delete existing then insert
            await session.execute(
                text("DELETE FROM vector_memory WHERE id = :id"), {"id": doc_id}
            )
            await session.execute(
                text("""
                    INSERT INTO vector_memory (id, content, scope, scope_parts, scope_depth, embedding, metadata)
                    VALUES (:id, :content, :scope, :parts, :depth, :embedding, :metadata)
                """),
                {
                    "id": doc_id,
                    "content": content,
                    "scope": scope,
                    "parts": parts,
                    "depth": depth,
                    "embedding": str(embedding),  # pgvector accepts string format
                    "metadata": json.dumps(meta),
                },
            )
            await session.commit()

    async def search_async(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        """Async kNN vector similarity search with optional scope filter."""
        self._ensure_initialized()
        await self._ensure_table()

        from sqlalchemy import text

        # pgvector cosine distance: embedding <=> query_vector
        # Lower distance = more similar
        query_str = str(query_embedding)

        if scope:
            # Scope filter: exact match OR prefix match (NooS pattern)
            sql = text("""
                SELECT id, content, scope, metadata,
                       embedding <=> :query AS distance
                FROM vector_memory
                WHERE scope = :scope OR scope LIKE :scope_prefix
                ORDER BY embedding <=> :query
                LIMIT :k
            """)
            params = {
                "query": query_str,
                "scope": scope,
                "scope_prefix": scope + "/%",
                "k": k,
            }
        else:
            sql = text("""
                SELECT id, content, scope, metadata,
                       embedding <=> :query AS distance
                FROM vector_memory
                ORDER BY embedding <=> :query
                LIMIT :k
            """)
            params = {"query": query_str, "k": k}

        async with self._session_factory() as session:
            result = await session.execute(sql, params)
            rows = result.fetchall()

        docs = []
        for row in rows:
            import json
            docs.append({
                "id": row[0],
                "content": row[1],
                "scope": row[2],
                "distance": row[4],
                "metadata": json.loads(row[3]) if row[3] else {},
            })
        return docs

    async def delete_async(self, doc_id: str) -> None:
        """Async delete document by ID."""
        self._ensure_initialized()
        from sqlalchemy import text

        async with self._session_factory() as session:
            await session.execute(
                text("DELETE FROM vector_memory WHERE id = :id"), {"id": doc_id}
            )
            await session.commit()

    async def count_async(self, scope: str | None = None) -> int:
        """Async count documents, optionally filtered by scope."""
        self._ensure_initialized()
        from sqlalchemy import text

        if scope:
            sql = text("""
                SELECT COUNT(*) FROM vector_memory
                WHERE scope = :scope OR scope LIKE :scope_prefix
            """)
            params = {"scope": scope, "scope_prefix": scope + "/%"}
        else:
            sql = text("SELECT COUNT(*) FROM vector_memory")
            params = {}

        async with self._session_factory() as session:
            result = await session.execute(sql, params)
            return result.scalar()

    # Sync wrappers for Protocol compatibility
    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        import asyncio
        asyncio.run(self.save_async(doc_id, content, embedding, metadata))

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        import asyncio
        return asyncio.run(self.search_async(query_embedding, k, scope))

    def delete(self, doc_id: str) -> None:
        import asyncio
        asyncio.run(self.delete_async(doc_id))

    def count(self, scope: str | None = None) -> int:
        import asyncio
        return asyncio.run(self.count_async(scope))

    async def close(self) -> None:
        if self._engine:
            await self._engine.dispose()


class ESVectorBackend:
    """Elasticsearch vector storage backend.

    Uses your local ES cluster (cc_elasticsearch) for full-text search
    + kNN vector search. ES handles complex queries and aggregations
    that pgvector doesn't support well.
    """

    def __init__(
        self,
        index_name: str = "cc_memory",
        vector_dim: int = 384,
        url: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        self._index_name = index_name
        self._vector_dim = vector_dim
        self._client = None
        self._url = url
        self._user = user
        self._password = password
        self._initialized = False

    def _ensure_client(self) -> Any:
        if self._client is None:
            import os
            url = self._url or os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
            user = self._user or os.environ.get("ELASTICSEARCH_USER", "elastic")
            password = self._password or os.environ.get("ELASTICSEARCH_PASSWORD", "123456")
            try:
                from elasticsearch import Elasticsearch
            except ImportError as e:
                raise ImportError("Install 'elasticsearch' for ES vector storage") from e
            self._client = Elasticsearch(url, basic_auth=(user, password), request_timeout=30)
        return self._client

    def _ensure_index(self) -> None:
        if self._initialized:
            return
        client = self._ensure_client()
        if not client.indices.exists(index=self._index_name):
            mapping = {
                "properties": {
                    "content": {"type": "text"},
                    "scope": {"type": "keyword"},
                    "scope_parts": {"type": "keyword"},
                    "scope_depth": {"type": "integer"},
                    "embedding": {"type": "dense_vector", "dims": self._vector_dim, "index": True, "similarity": "cosine"},
                    "metadata": {"type": "object", "enabled": False},
                    "created_at": {"type": "date"},
                }
            }
            client.indices.create(index=self._index_name, mappings=mapping)
        self._initialized = True

    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        self._ensure_index()
        meta = metadata or {}
        scope = meta.get("scope", "/")
        parts, depth = _decompose_scope(scope)
        self._ensure_client().index(
            index=self._index_name, id=doc_id,
            document={"content": content, "scope": scope, "scope_parts": parts, "scope_depth": depth, "embedding": embedding, "metadata": meta},
        )

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        self._ensure_index()
        body = {"size": k, "query": {"bool": {"must": [{"knn": {"field": "embedding", "query_vector": query_embedding, "k": k, "num_candidates": k * 10}}]}}}
        if scope:
            body["query"]["bool"]["filter"] = [{"bool": {"should": [{"term": {"scope": scope}}, {"prefix": {"scope": scope + "/"}}], "minimum_should_match": 1}}]
        response = self._ensure_client().search(index=self._index_name, body=body)
        results = []
        for hit in response.get("hits", {}).get("hits", []):
            results.append({"id": hit["_id"], "content": hit["_source"].get("content", ""), "distance": hit.get("_score", 0.0), "metadata": hit["_source"].get("metadata", {}), "scope": hit["_source"].get("scope", "")})
        return results

    def delete(self, doc_id: str) -> None:
        self._ensure_index()
        try:
            self._ensure_client().delete(index=self._index_name, id=doc_id)
        except Exception:
            pass

    def count(self, scope: str | None = None) -> int:
        self._ensure_index()
        if scope:
            response = self._ensure_client().count(index=self._index_name, body={"query": {"bool": {"should": [{"term": {"scope": scope}}, {"prefix": {"scope": scope + "/"}}], "minimum_should_match": 1}}})
        else:
            response = self._ensure_client().count(index=self._index_name)
        return response.get("count", 0)


class ChromaVectorBackend:
    """ChromaDB fallback for CI/testing (no Docker needed)."""

    def __init__(self, collection_name: str = "cc_memory") -> None:
        self._collection_name = collection_name
        self._client = None
        self._collection = None

    def _ensure_initialized(self) -> None:
        if self._collection is not None:
            return
        try:
            import chromadb
        except ImportError as e:
            raise ImportError("Install 'chromadb' for local vector storage") from e
        self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(name=self._collection_name)

    def save(self, doc_id: str, content: str, embedding: list[float] | None = None, metadata: dict[str, Any] | None = None) -> None:
        self._ensure_initialized()
        meta = metadata or {}
        clean_meta = {k: str(v) if not isinstance(v, (str, int, float, bool)) else v for k, v in meta.items()}
        if embedding:
            self._collection.add(ids=[doc_id], documents=[content], embeddings=[embedding], metadatas=[clean_meta])
        else:
            self._collection.add(ids=[doc_id], documents=[content], metadatas=[clean_meta])

    def search(self, query_embedding: list[float] | None = None, k: int = 5, scope: str | None = None, query_text: str | None = None) -> list[dict[str, Any]]:
        self._ensure_initialized()
        n = min(k, self._collection.count())
        if n == 0:
            return []
        where = {"scope": scope} if scope else None
        if query_embedding:
            results = self._collection.query(query_embeddings=[query_embedding], n_results=n, where=where)
        elif query_text:
            results = self._collection.query(query_texts=[query_text], n_results=n, where=where)
        else:
            return []
        docs = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                docs.append({"id": results["ids"][0][i], "content": doc, "distance": results["distances"][0][i] if "distances" in results else None, "metadata": results["metadatas"][0][i] if "metadatas" in results else {}})
        return docs

    def delete(self, doc_id: str) -> None:
        self._ensure_initialized()
        try:
            self._collection.delete(ids=[doc_id])
        except Exception:
            pass

    def count(self, scope: str | None = None) -> int:
        self._ensure_initialized()
        if scope:
            return self._collection.count(where={"scope": scope})
        return self._collection.count()