"""Tests for MemorySearchTool — vector-based memory search (replaces ES HistorySearchTool)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cc.langgraph.tools.memory_search import MemorySearchTool
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import VectorStorageBackend


class FakeVectorBackend:
    """In-memory backend for testing."""

    def __init__(self, distance: float = 0.3) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self._distance = distance

    def save(self, doc_id, content, embedding, metadata=None):
        self.docs[doc_id] = {"content": content, "embedding": embedding, "metadata": metadata or {}}

    def search(self, query_embedding, k=5, scope=None):
        # Return all docs sorted by fake similarity
        results = []
        for doc_id, data in self.docs.items():
            if scope and data["metadata"].get("scope") != scope:
                continue
            results.append({
                "id": doc_id,
                "content": data["content"],
                "distance": self._distance,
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
def tool(fake_cache, fake_backend) -> MemorySearchTool:
    return MemorySearchTool(vector_backend=fake_backend, embedding_cache=fake_cache, k=5, min_score=0.3)


@pytest.mark.asyncio
async def test_search_returns_results(tool, fake_backend):
    """Search finds indexed documents."""
    fake_backend.save("doc1", "auth bug fix", [0.1] * 384, {"type": "turn", "scope": "/proj"})
    result = await tool._arun(query="auth bug")
    assert "Found 1 relevant memories" in result


@pytest.mark.asyncio
async def test_search_returns_structured_evidence_metadata(tool, fake_backend, monkeypatch):
    """Structured invocation returns evidence pack metadata for audit/UI."""
    from cc.config import reset_config

    monkeypatch.setenv("CC_RAG_RETRIEVAL_STRATEGY", "vector")
    monkeypatch.setenv("CC_RAG_MAX_HOPS", "2")
    reset_config()
    fake_backend.save("doc1", "auth bug fix", [0.1] * 384, {"type": "turn", "scope": "/proj"})

    payload = await tool.ainvoke_with_metadata({"query": "auth bug", "scope": "/proj"})

    assert "Found 1 relevant memories" in payload["content"]
    rag = payload["metadata"]["rag"]
    assert rag["evidence_count"] == 1
    assert rag["evidence_pack"]["items"][0]["snippet"] == "auth bug fix"
    assert rag["evidence_pack"]["hops"][0]["hop"] == 1
    reset_config()


@pytest.mark.asyncio
async def test_search_no_results(tool):
    """Search with empty backend returns no results."""
    result = await tool._arun(query="anything")
    assert "No matching memories" in result


@pytest.mark.asyncio
async def test_search_below_threshold(fake_cache):
    """Results below min_score are filtered out."""
    # Backend returns distance=0.9 → similarity=0.1 < threshold 0.3
    backend = FakeVectorBackend(distance=0.9)
    backend.save("doc1", "text", [0.1] * 384, {"type": "turn"})
    tool = MemorySearchTool(vector_backend=backend, embedding_cache=fake_cache, min_score=0.3)
    result = await tool._arun(query="query")
    assert "No matching memories found above similarity threshold" in result


@pytest.mark.asyncio
async def test_search_with_scope_filter(tool, fake_backend):
    """Search filters by scope."""
    fake_backend.save("doc1", "text1", [0.1] * 384, {"type": "turn", "scope": "/proj1"})
    fake_backend.save("doc2", "text2", [0.1] * 384, {"type": "turn", "scope": "/proj2"})
    result = await tool._arun(query="text", scope="/proj1")
    # Only proj1 docs should appear
    assert "Found 1 relevant memories" in result


@pytest.mark.asyncio
async def test_format_compact_summary(tool, fake_backend):
    """Compact summaries are labeled correctly."""
    fake_backend.save("doc1", "summary text", [0.1] * 384, {"type": "compact_summary", "scope": "/proj"})
    result = await tool._arun(query="summary")
    assert "[compact summary]" in result


@pytest.mark.asyncio
async def test_format_turn(tool, fake_backend):
    """Turn results show role label."""
    fake_backend.save("doc1", "user question", [0.1] * 384, {"type": "turn", "role": "user", "scope": "/proj"})
    result = await tool._arun(query="question")
    assert "[user]" in result


@pytest.mark.asyncio
async def test_content_truncation(tool, fake_backend):
    """Long content is truncated to 300 chars in output."""
    long_content = "x" * 500
    fake_backend.save("doc1", long_content, [0.1] * 384, {"type": "turn", "scope": "/proj"})
    result = await tool._arun(query="x")
    assert "..." in result


@pytest.mark.asyncio
async def test_no_backend_configured():
    """Tool with no backend returns unavailable message."""
    tool = MemorySearchTool(vector_backend=None, embedding_cache=None)
    result = await tool._arun(query="test")
    assert "not available" in result


@pytest.mark.asyncio
async def test_search_error_handling():
    """Search error is handled gracefully."""
    class ErrorBackend:
        def search(self, query_embedding, k=5, scope=None):
            raise RuntimeError("backend crashed")

    tool = MemorySearchTool(vector_backend=ErrorBackend(), embedding_cache=_make_cache())
    result = await tool._arun(query="test")
    assert "Memory search error" in result


def test_concurrency_safe(tool):
    """MemorySearchTool is concurrency-safe (read-only)."""
    assert tool.is_concurrency_safe() is True