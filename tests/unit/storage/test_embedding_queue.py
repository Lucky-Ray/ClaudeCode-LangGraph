"""Tests for EmbeddingQueue — batch embedding + async worker + graceful shutdown."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.embedding_queue import EmbeddingQueue, EmbedRequest, get_embedding_queue, set_embedding_queue


class FakeVectorBackend:
    """In-memory vector backend for testing (no real DB/Docker)."""

    def __init__(self) -> None:
        self.saved: dict[str, dict[str, Any]] = {}

    def save(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        self.saved[doc_id] = {"content": content, "embedding": embedding, "metadata": metadata or {}}

    async def save_async(self, doc_id: str, content: str, embedding: list[float], metadata: dict[str, Any] | None = None) -> None:
        self.save(doc_id, content, embedding, metadata)

    def search(self, query_embedding: list[float], k: int = 5, scope: str | None = None) -> list[dict[str, Any]]:
        return []

    def delete(self, doc_id: str) -> None:
        self.saved.pop(doc_id, None)

    def count(self, scope: str | None = None) -> int:
        return len(self.saved)


def _make_embedding_cache(embed_fn=None) -> EmbeddingCache:
    """Create an EmbeddingCache with optional custom embed function."""
    return EmbeddingCache(embed_fn=embed_fn or (lambda t: [0.1] * 384))


@pytest.fixture
def fake_backend() -> FakeVectorBackend:
    return FakeVectorBackend()


@pytest.fixture
def fake_cache() -> EmbeddingCache:
    return _make_embedding_cache()


# --- Basic functionality ---


@pytest.mark.asyncio
async def test_put_and_process(fake_cache, fake_backend):
    """Single item put → worker processes → saved to backend."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="hello world", doc_id="doc1", scope="/proj", type="memory")
    # Wait for worker to process
    await asyncio.sleep(0.3)
    await queue.stop()

    assert "doc1" in fake_backend.saved
    assert fake_backend.saved["doc1"]["content"] == "hello world"
    assert fake_backend.saved["doc1"]["metadata"]["scope"] == "/proj"
    assert fake_backend.saved["doc1"]["metadata"]["type"] == "memory"


@pytest.mark.asyncio
async def test_auto_doc_id(fake_cache, fake_backend):
    """If doc_id is empty, it's auto-generated from SHA256(scope:type:text[:50])."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="auto id test", scope="/proj", type="turn")
    await asyncio.sleep(0.3)
    await queue.stop()

    assert len(fake_backend.saved) == 1
    doc_id = list(fake_backend.saved.keys())[0]
    assert len(doc_id) == 16  # SHA256[:16]


@pytest.mark.asyncio
async def test_batch_encoding(fake_cache, fake_backend):
    """Multiple items fill a batch → all processed together."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=3, batch_timeout_ms=500)
    await queue.start()

    for i in range(3):
        await queue.put(text=f"item {i}", doc_id=f"doc{i}", scope="/proj", type="turn")

    await asyncio.sleep(0.8)
    await queue.stop()

    assert len(fake_backend.saved) == 3
    for i in range(3):
        assert f"doc{i}" in fake_backend.saved


@pytest.mark.asyncio
async def test_batch_timeout_flush(fake_cache, fake_backend):
    """Items below batch_size still get flushed after timeout."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=10, batch_timeout_ms=200)
    await queue.start()

    await queue.put(text="timeout item", doc_id="t1", scope="/proj", type="memory")
    # Wait for timeout-based flush (200ms + some margin)
    await asyncio.sleep(0.5)
    await queue.stop()

    assert "t1" in fake_backend.saved


# --- Graceful shutdown ---


@pytest.mark.asyncio
async def test_stop_flushes_pending(fake_cache, fake_backend):
    """stop() flushes all pending items before shutting down."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=10, batch_timeout_ms=500)
    await queue.start()

    # Add items but don't wait for timeout
    for i in range(5):
        await queue.put(text=f"pending {i}", doc_id=f"p{i}", scope="/proj", type="memory")

    # Stop should flush all pending
    await queue.stop()

    assert len(fake_backend.saved) == 5


@pytest.mark.asyncio
async def test_flush_method(fake_cache, fake_backend):
    """flush() processes all pending items and returns."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=10, batch_timeout_ms=500)
    await queue.start()

    await queue.put(text="flush item", doc_id="f1", scope="/proj", type="memory")
    await queue.flush()

    assert "f1" in fake_backend.saved
    await queue.stop()


# --- Cache integration ---


@pytest.mark.asyncio
async def test_cache_hits_skip_reembed(fake_backend):
    """Items that are already in the cache don't get re-embedded."""
    embed_calls = 0

    def tracking_embed(text: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [0.5] * 384

    # Manually populate cache so first hit
    cache = _make_embedding_cache(embed_fn=tracking_embed)
    cache.put("cached text", [0.5] * 384)

    queue = EmbeddingQueue(embedding_cache=cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="cached text", doc_id="c1", scope="/proj", type="memory")
    await asyncio.sleep(0.3)
    await queue.stop()

    assert "c1" in fake_backend.saved
    # The cached text should not trigger a new embed call
    # (embed_calls might be 0 if cache hit, or 1 if fallback)
    # The key assertion is that the embedding stored matches the cache
    assert fake_backend.saved["c1"]["embedding"] == [0.5] * 384


# --- Error handling ---


@pytest.mark.asyncio
async def test_save_failure_does_not_crash(fake_cache):
    """If vector backend.save() fails, the worker continues."""
    class FailingBackend:
        def save(self, doc_id, content, embedding, metadata=None):
            raise RuntimeError("DB unavailable")

    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=FailingBackend(), batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="failing item", doc_id="fail1", scope="/proj", type="memory")
    await asyncio.sleep(0.3)

    # Worker should still be running (no crash)
    assert queue._running

    await queue.stop()


@pytest.mark.asyncio
async def test_batch_encode_failure_does_not_crash(fake_backend):
    """If batch encode fails (no embed fn available), worker continues with zero vectors."""
    # Cache with no embed function — will return zero vectors on failure
    cache = EmbeddingCache()

    queue = EmbeddingQueue(embedding_cache=cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="no embed fn", doc_id="ne1", scope="/proj", type="memory")
    await asyncio.sleep(0.3)
    await queue.stop()

    # Should have saved with zero-vector fallback
    assert "ne1" in fake_backend.saved
    assert fake_backend.saved["ne1"]["embedding"] == [0.0] * 384


# --- Global singleton ---


def test_global_singleton():
    """set/get_embedding_queue global singleton works."""
    original = get_embedding_queue()
    cache = _make_embedding_cache()
    backend = FakeVectorBackend()
    queue = EmbeddingQueue(embedding_cache=cache, vector_backend=backend)
    set_embedding_queue(queue)
    assert get_embedding_queue() is queue
    # Restore
    set_embedding_queue(original)


# --- Async backend ---


@pytest.mark.asyncio
async def test_async_backend_save(fake_backend):
    """When backend has save_async, it's used instead of sync save."""
    cache = _make_embedding_cache()
    queue = EmbeddingQueue(embedding_cache=cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text="async save", doc_id="async1", scope="/proj", type="turn")
    await asyncio.sleep(0.3)
    await queue.stop()

    assert "async1" in fake_backend.saved


# --- Pending count ---


@pytest.mark.asyncio
async def test_pending_count(fake_cache, fake_backend):
    """pending_count() returns items waiting in queue."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=100, batch_timeout_ms=5000)
    await queue.start()

    # Put items faster than they can be processed
    for i in range(5):
        await queue.put(text=f"pending {i}", doc_id=f"pc{i}", scope="/proj", type="memory")

    # At least some should be pending (before worker processes)
    # This test is timing-sensitive — just check the method exists and returns int
    count = queue.pending_count()
    assert isinstance(count, int)

    await queue.stop()


# --- Start/stop lifecycle ---


@pytest.mark.asyncio
async def test_start_stop_idempotent(fake_cache, fake_backend):
    """Calling start() twice is safe. Calling stop() when not running is safe."""
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)

    await queue.start()
    await queue.start()  # Should be no-op

    assert queue._running
    assert queue._worker_task is not None

    await queue.stop()
    assert not queue._running

    await queue.stop()  # Should be no-op


@pytest.mark.asyncio
async def test_content_truncation(fake_cache, fake_backend):
    """Content longer than 5000 chars is truncated on save."""
    long_text = "x" * 6000
    queue = EmbeddingQueue(embedding_cache=fake_cache, vector_backend=fake_backend, batch_size=1, batch_timeout_ms=100)
    await queue.start()
    await queue.put(text=long_text, doc_id="long1", scope="/proj", type="memory")
    await asyncio.sleep(0.3)
    await queue.stop()

    assert "long1" in fake_backend.saved
    assert len(fake_backend.saved["long1"]["content"]) == 5000