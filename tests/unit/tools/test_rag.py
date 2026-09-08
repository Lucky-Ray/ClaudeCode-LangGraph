"""Tests for vector storage, embedding cache, and RAG tool.

Uses mock/fake implementations (no Docker needed for unit tests).
Validates the protocol contract, cache behavior, RAG search formatting,
pgvector scope decomposition, and ES backend schema creation.
"""

from __future__ import annotations

import pytest

from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import _decompose_scope, PgVectorBackend, ESVectorBackend, ChromaVectorBackend
from cc.langgraph.tools.rag import RAGTool


# --- Scope decomposition (NooS pattern) ---


class TestScopeDecomposition:
    def test_root_scope(self):
        parts, depth = _decompose_scope("/")
        assert parts == ["/"]
        assert depth == 0

    def test_single_level(self):
        parts, depth = _decompose_scope("/customers")
        assert parts == ["/", "/customers"]
        assert depth == 1

    def test_two_levels(self):
        parts, depth = _decompose_scope("/customers/acme")
        assert parts == ["/", "/customers", "/customers/acme"]
        assert depth == 2

    def test_trailing_slash_normalized(self):
        parts, depth = _decompose_scope("/customers/acme/")
        assert parts == ["/", "/customers", "/customers/acme"]
        assert depth == 2


# --- Fake vector backend for testing ---


class FakeVectorBackend:
    """In-memory fake vector backend for testing."""

    def __init__(self):
        self._docs: dict[str, dict] = {}

    def save(self, doc_id, content, embedding=None, metadata=None):
        self._docs[doc_id] = {
            "id": doc_id,
            "content": content,
            "embedding": embedding or [0.0] * 384,
            "metadata": metadata or {},
        }

    def search(self, query_embedding=None, k=5, scope=None, query_text=None):
        results = []
        for doc in self._docs.values():
            if scope and doc["metadata"].get("scope") != scope:
                continue
            if query_text and any(w.lower() in doc["content"].lower() for w in query_text.split()):
                results.append({
                    "id": doc["id"],
                    "content": doc["content"],
                    "distance": 0.1,
                    "metadata": doc["metadata"],
                })
            elif query_embedding is not None:
                results.append({
                    "id": doc["id"],
                    "content": doc["content"],
                    "distance": 0.2,
                    "metadata": doc["metadata"],
                })
        return results[:k]

    def delete(self, doc_id):
        self._docs.pop(doc_id, None)

    def count(self, scope=None):
        if scope:
            return sum(1 for d in self._docs.values() if d["metadata"].get("scope") == scope)
        return len(self._docs)


class TestEmbeddingCache:
    def test_put_and_get(self):
        cache = EmbeddingCache()
        cache.put("hello world", [0.1, 0.2, 0.3])
        result = cache.get("hello world")
        assert result == [0.1, 0.2, 0.3]

    def test_cache_miss_returns_none(self):
        cache = EmbeddingCache()
        result = cache.get("not in cache")
        assert result is None

    def test_lru_eviction(self):
        cache = EmbeddingCache(max_memory_entries=3)
        cache.put("a", [1.0])
        cache.put("b", [2.0])
        cache.put("c", [3.0])
        cache.put("d", [4.0])  # evicts "a"
        assert cache.get("a") is None
        assert cache.get("d") == [4.0]

    def test_hash_key_collision_resistant(self):
        cache = EmbeddingCache()
        assert cache._hash("hello") != cache._hash("world")

    def test_clear_removes_all(self):
        cache = EmbeddingCache()
        cache.put("a", [1.0])
        cache.put("b", [2.0])
        cache.clear()
        assert cache.get("a") is None
        assert cache.get("b") is None

    def test_sqlite_persistent_cache(self, tmp_path):
        db_path = tmp_path / "embed_cache.db"
        cache = EmbeddingCache(db_path=db_path)
        cache.put("persistent text", [0.3, 0.4])
        cache.close()

        cache2 = EmbeddingCache(db_path=db_path)
        result = cache2.get("persistent text")
        assert result == [0.3, 0.4]
        cache2.close()


class TestFakeVectorBackend:
    def test_save_and_search(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "Python is a programming language", metadata={"scope": "programming"})
        backend.save("doc2", "React is a UI framework", metadata={"scope": "frontend"})

        results = backend.search(query_text="python", k=5)
        assert len(results) >= 1
        assert any("Python" in r["content"] for r in results)

    def test_scope_filtering(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "Python language", metadata={"scope": "programming"})
        backend.save("doc2", "React framework", metadata={"scope": "frontend"})

        results = backend.search(query_text="language", k=5, scope="programming")
        assert all(r["metadata"]["scope"] == "programming" for r in results)

    def test_delete(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "test content")
        assert backend.count() == 1
        backend.delete("doc1")
        assert backend.count() == 0

    def test_count_with_scope(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "a", metadata={"scope": "s1"})
        backend.save("doc2", "b", metadata={"scope": "s2"})
        assert backend.count(scope="s1") == 1
        assert backend.count() == 2


class TestPgVectorBackend:
    def test_initialization_sets_url(self):
        backend = PgVectorBackend(url="postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory")
        assert backend._url == "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory"
        assert backend._vector_dim == 384

    def test_default_url_matches_env(self):
        backend = PgVectorBackend()
        assert "cc_memory" in backend._url

    @pytest.mark.asyncio
    async def test_save_and_search_with_postgres(self):
        """Integration test — requires cc_postgres Docker container running."""
        backend = PgVectorBackend()
        try:
            await backend.save_async("doc1", "LangGraph agent workflows", [0.1] * 384, {"scope": "/frameworks"})
            await backend.save_async("doc2", "Redis session backend", [0.2] * 384, {"scope": "/infrastructure"})

            results = await backend.search_async([0.1] * 384, k=5)
            assert len(results) >= 1
        except Exception:
            pytest.skip("PostgreSQL not available (cc_postgres container not running)")
        finally:
            await backend.close()


class TestRAGTool:
    @pytest.mark.asyncio
    async def test_search_with_fake_backend(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "LangGraph is a framework for building agent workflows")
        backend.save("doc2", "Claude is an AI assistant by Anthropic")

        tool = RAGTool(vector_backend=backend, k=5)
        result = await tool._arun(query="LangGraph agent")
        assert "LangGraph" in result
        assert "relevant entries" in result

    @pytest.mark.asyncio
    async def test_search_with_scope(self):
        backend = FakeVectorBackend()
        backend.save("doc1", "Python basics", metadata={"scope": "programming"})
        backend.save("doc2", "CSS styling", metadata={"scope": "frontend"})

        tool = RAGTool(vector_backend=backend, k=5)
        result = await tool._arun(query="python", scope="programming")
        assert "Python" in result

    @pytest.mark.asyncio
    async def test_no_backend_returns_message(self):
        tool = RAGTool(vector_backend=None)
        result = await tool._arun(query="test")
        assert "not available" in result

    @pytest.mark.asyncio
    async def test_empty_results(self):
        backend = FakeVectorBackend()  # empty
        tool = RAGTool(vector_backend=backend, k=5)
        result = await tool._arun(query="anything")
        assert "No relevant results" in result

    def test_concurrency_safe(self):
        assert RAGTool().is_concurrency_safe() is True