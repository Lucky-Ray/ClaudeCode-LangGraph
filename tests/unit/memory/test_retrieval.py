"""Tests for MemoryRetriever and rag_retrieval_node (Batch 35)."""

from __future__ import annotations

from typing import Any

import pytest

from cc.memory.retrieval import Memory, MemoryRetriever
from cc.langgraph.rag_retrieval import format_rag_context
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import ChromaVectorBackend


class FakeVectorBackend:
    """In-memory backend with pre-populated docs."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}

    def save(self, doc_id, content, embedding, metadata=None):
        self.docs[doc_id] = {"content": content, "embedding": embedding, "metadata": metadata or {}}

    async def save_async(self, doc_id, content, embedding, metadata=None):
        self.save(doc_id, content, embedding, metadata)

    def search(self, query_embedding, k=5, scope=None):
        results = []
        for doc_id, data in self.docs.items():
            if scope and data["metadata"].get("scope") != scope:
                continue
            results.append({
                "id": doc_id,
                "content": data["content"],
                "distance": 0.3,  # fake similarity=0.7
                "metadata": data["metadata"],
            })
        return results[:k]


def _make_cache() -> EmbeddingCache:
    return EmbeddingCache(embed_fn=(lambda _: [0.1] * 384))


@pytest.fixture
def fake_backend() -> FakeVectorBackend:
    return FakeVectorBackend()


@pytest.fixture
def fake_cache() -> EmbeddingCache:
    return _make_cache()


@pytest.fixture
def retriever(fake_cache, fake_backend) -> MemoryRetriever:
    return MemoryRetriever(vector_backend=fake_backend, embedding_cache=fake_cache, strategy="vector")


class TestMemoryRetriever:
    """Test MemoryRetriever — RAG-based memory retrieval."""

    @pytest.mark.asyncio
    async def test_retrieve_by_scope(self, retriever, fake_backend):
        """Retrieve memories filtered by scope."""
        fake_backend.save("d1", "auth bug fix", [0.1] * 384, {"type": "project", "scope": "/proj1"})
        fake_backend.save("d2", "user preference", [0.1] * 384, {"type": "user", "scope": "/proj1"})
        results = await retriever.retrieve(query="auth", scope="/proj1")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_retrieve_type_filter(self, retriever, fake_backend):
        """Filter by type: only project/reference, not user/feedback."""
        fake_backend.save("d1", "project info", [0.1] * 384, {"type": "project", "scope": "/p"})
        fake_backend.save("d2", "user info", [0.1] * 384, {"type": "user", "scope": "/p"})
        results = await retriever.retrieve(query="info", scope="/p", types=["project"])
        assert all(m.type == "project" for m in results)

    @pytest.mark.asyncio
    async def test_budget_truncation(self, fake_cache):
        """Token budget truncation: stop adding when max_tokens exceeded."""
        backend = FakeVectorBackend()
        # Add memories with varying sizes
        backend.docs["d1"] = {"content": "x" * 2000, "embedding": [0.1]*384, "metadata": {"type": "project", "scope": "/p"}, "distance": 0.3}  # ~500 tokens
        backend.docs["d2"] = {"content": "y" * 2000, "embedding": [0.1]*384, "metadata": {"type": "project", "scope": "/p"}, "distance": 0.4}  # ~500 tokens
        backend.docs["d3"] = {"content": "z" * 2000, "embedding": [0.1]*384, "metadata": {"type": "project", "scope": "/p"}, "distance": 0.5}  # ~500 tokens
        retriever = MemoryRetriever(vector_backend=backend, embedding_cache=fake_cache, strategy="vector")
        results = await retriever.retrieve(query="test", scope="/p", max_tokens=800)
        # Should only include 1-2 memories (each ~500 tokens, budget 800)
        total_est = sum(m.token_estimate() for m in results)
        assert total_est <= 800

    @pytest.mark.asyncio
    async def test_min_score_threshold(self, retriever, fake_backend):
        """Memories below min_score are filtered out."""
        # Override search to return high-distance results
        class LowScoreBackend(FakeVectorBackend):
            def search(self, qe, k=5, scope=None):
                return [{"id": "d1", "content": "text", "distance": 0.9, "metadata": {"type": "project", "scope": "/p"}}]
        retriever = MemoryRetriever(vector_backend=LowScoreBackend(), embedding_cache=fake_cache, strategy="vector")
        results = await retriever.retrieve(query="test", scope="/p", min_score=0.3)
        assert len(results) == 0  # similarity=0.1 < threshold 0.3

    @pytest.mark.asyncio
    async def test_empty_results(self, retriever):
        """No memories in backend returns empty list."""
        results = await retriever.retrieve(query="test", scope="/nonexistent")
        assert results == []


class TestFormatRagContext:
    """Test format_rag_context — formatting for system prompt."""

    def test_empty_memories(self):
        """Empty list returns empty string."""
        assert format_rag_context([]) == ""

    def test_single_memory(self):
        """Single memory formatted correctly."""
        m = Memory(id="d1", content="auth bug info", type="project", scope="/p", score=0.87, metadata={})
        result = format_rag_context([m])
        assert "## Relevant memories" in result
        assert "project" in result
        assert "score: 0.87" in result

    def test_multiple_types(self):
        """Different types get different labels."""
        memories = [
            Memory(id="d1", content="a", type="project", scope="/p", score=0.8, metadata={}),
            Memory(id="d2", content="b", type="reference", scope="/p", score=0.6, metadata={}),
        ]
        result = format_rag_context(memories)
        assert "project" in result
        assert "reference" in result

    def test_content_truncation(self):
        """Long content truncated to 300 chars."""
        m = Memory(id="d1", content="x" * 500, type="project", scope="/p", score=0.8, metadata={})
        result = format_rag_context([m])
        assert "..." in result


class TestMemoryTokenEstimate:
    """Test Memory.token_estimate — rough token count."""

    def test_short_content(self):
        m = Memory(id="d1", content="hello", type="project", scope="/p", score=0.8, metadata={})
        assert m.token_estimate() == 2  # 5 chars / 4 + 1

    def test_long_content(self):
        m = Memory(id="d1", content="x" * 4000, type="project", scope="/p", score=0.8, metadata={})
        assert m.token_estimate() == 1001