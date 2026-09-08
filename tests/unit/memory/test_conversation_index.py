"""Tests for ConversationIndexer — vector-based conversation indexing (replaces ES)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cc.memory.conversation_index import ConversationIndexer
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import ChromaVectorBackend


class FakeVectorBackend:
    """In-memory backend for testing ConversationIndexer."""

    def __init__(self) -> None:
        self.saved: dict[str, dict[str, Any]] = {}

    def save(self, doc_id, content, embedding, metadata=None):
        self.saved[doc_id] = {"content": content, "embedding": embedding, "metadata": metadata or {}}

    async def save_async(self, doc_id, content, embedding, metadata=None):
        self.save(doc_id, content, embedding, metadata)

    def search(self, query_embedding, k=5, scope=None):
        return []

    def delete(self, doc_id):
        self.saved.pop(doc_id, None)

    def count(self, scope=None):
        return len(self.saved)


def _make_cache() -> EmbeddingCache:
    return EmbeddingCache(embed_fn=lambda t: [0.1] * 384)


@pytest.fixture
def fake_backend() -> FakeVectorBackend:
    return FakeVectorBackend()


@pytest.fixture
def fake_cache() -> EmbeddingCache:
    return _make_cache()


@pytest.fixture
def indexer(fake_cache, fake_backend) -> ConversationIndexer:
    return ConversationIndexer(embedding_cache=fake_cache, vector_backend=fake_backend)


@pytest.mark.asyncio
async def test_index_turn(indexer, fake_backend):
    """Index a conversation turn to vector storage."""
    await indexer.index_turn(
        session_id="session1",
        turn_index=0,
        role="user",
        content="How do I fix the auth bug?",
        scope="/proj1",
    )
    assert len(fake_backend.saved) == 1
    doc_id = list(fake_backend.saved.keys())[0]
    assert fake_backend.saved[doc_id]["content"] == "How do I fix the auth bug?"
    assert fake_backend.saved[doc_id]["metadata"]["type"] == "turn"
    assert fake_backend.saved[doc_id]["metadata"]["role"] == "user"
    assert fake_backend.saved[doc_id]["metadata"]["scope"] == "/proj1"


@pytest.mark.asyncio
async def test_index_turn_with_tools(indexer, fake_backend):
    """Index a turn with tools_used metadata."""
    await indexer.index_turn(
        session_id="session1",
        turn_index=1,
        role="assistant",
        content="I ran grep to find the issue",
        scope="/proj1",
        tools_used=["grep", "file_read"],
    )
    doc_id = list(fake_backend.saved.keys())[0]
    assert fake_backend.saved[doc_id]["metadata"]["tools_used"] == ["grep", "file_read"]


@pytest.mark.asyncio
async def test_index_summary(indexer, fake_backend):
    """Index a compact summary to vector storage."""
    await indexer.index_summary(
        session_id="session1",
        summary="User was debugging auth bug, found it was a token expiry issue",
        scope="/proj1",
    )
    assert len(fake_backend.saved) == 1
    doc_id = list(fake_backend.saved.keys())[0]
    assert fake_backend.saved[doc_id]["content"] == "User was debugging auth bug, found it was a token expiry issue"
    assert fake_backend.saved[doc_id]["metadata"]["type"] == "compact_summary"


@pytest.mark.asyncio
async def test_doc_id_generation(indexer, fake_backend):
    """Doc ID is deterministic SHA256[:16] of session:turn_index:role."""
    await indexer.index_turn(session_id="s1", turn_index=0, role="user", content="text", scope="/p")
    await indexer.index_turn(session_id="s1", turn_index=1, role="assistant", content="text2", scope="/p")
    # Two different doc IDs
    assert len(fake_backend.saved) == 2
    doc_ids = list(fake_backend.saved.keys())
    assert doc_ids[0] != doc_ids[1]


@pytest.mark.asyncio
async def test_content_truncation(indexer, fake_backend):
    """Content longer than 5000 chars is truncated."""
    long_text = "x" * 6000
    await indexer.index_turn(session_id="s1", turn_index=0, role="user", content=long_text, scope="/p")
    doc_id = list(fake_backend.saved.keys())[0]
    assert len(fake_backend.saved[doc_id]["content"]) == 5000


@pytest.mark.asyncio
async def test_index_failure_silent(fake_backend):
    """If embed+save fails, the indexer doesn't crash."""
    class FailingCache:
        async def embed(self, text):
            raise RuntimeError("embed failed")

    indexer = ConversationIndexer(embedding_cache=FailingCache(), vector_backend=fake_backend)
    await indexer.index_turn(session_id="s1", turn_index=0, role="user", content="text", scope="/p")
    # No crash, no saves
    assert len(fake_backend.saved) == 0


@pytest.mark.asyncio
async def test_async_backend_save(fake_cache):
    """When backend has save_async, it's used."""
    backend = FakeVectorBackend()
    indexer = ConversationIndexer(embedding_cache=fake_cache, vector_backend=backend)
    await indexer.index_turn(session_id="s1", turn_index=0, role="user", content="text", scope="/p")
    assert len(backend.saved) == 1


@pytest.mark.asyncio
async def test_multiple_turns_same_session(indexer, fake_backend):
    """Multiple turns in same session get different doc IDs."""
    for i in range(5):
        await indexer.index_turn(session_id="s1", turn_index=i, role="user", content=f"msg {i}", scope="/p")
    assert len(fake_backend.saved) == 5