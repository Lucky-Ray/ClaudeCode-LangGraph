"""Async EmbeddingQueue — batch embedding for non-blocking vector writes.

Collects embedding requests via put(), then a background worker batches
them (up to batch_size items or batch_timeout_ms elapsed) and encodes
them in bulk. Sentence-transformers batch encode is 5-10x faster than
single-item encode, and the main conversation loop never blocks on embed.

Usage:
    queue = EmbeddingQueue(embedding_cache=cache, vector_backend=backend)
    await queue.start()  # starts background worker
    await queue.put(text="some text", doc_id="abc", scope="/proj", type="turn", metadata={})
    ...
    await queue.stop()   # graceful shutdown, flushes pending items

When EmbeddingQueue is not available (e.g. before Batch 36), call sites
use the synchronous fallback pattern:
    # TODO(Batch 36): replace with EmbeddingQueue.put()
    embedding = await embedding_cache.embed(text)
    vector_backend.save(doc_id=..., content=text, embedding=embedding, ...)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from cc.tracing.metrics import (
    adjust_embedding_queue_depth,
    record_embedding_flush,
)

logger = logging.getLogger(__name__)


@dataclass
class EmbedRequest:
    """Single embedding request queued for batch processing."""

    text: str
    doc_id: str
    scope: str
    type: str  # turn / compact_summary / memory / etc.
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingQueue:
    """Async batch embedding queue with background worker.

    Items are collected via put(). The worker waits for either
    batch_size items or batch_timeout_ms, then encodes them all
    at once and saves to the vector backend.
    """

    def __init__(
        self,
        embedding_cache: Any,
        vector_backend: Any,
        batch_size: int = 10,
        batch_timeout_ms: int = 500,
    ) -> None:
        self._cache = embedding_cache
        self._backend = vector_backend
        self._batch_size = batch_size
        self._batch_timeout_ms = batch_timeout_ms
        self._queue: asyncio.Queue[EmbedRequest | None] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._running = False
        self._flush_event: asyncio.Event | None = None

    async def start(self) -> None:
        """Start the background worker task."""
        if self._running:
            return
        self._running = True
        self._flush_event = asyncio.Event()
        self._worker_task = asyncio.create_task(self._worker_loop())
        logger.info(
            "EmbeddingQueue started (batch_size=%d, timeout=%dms)",
            self._batch_size, self._batch_timeout_ms,
        )

    async def stop(self) -> None:
        """Graceful shutdown: signal worker to stop, wait for flush."""
        if not self._running:
            return
        self._running = False
        # Signal worker to exit
        await self._queue.put(None)
        if self._worker_task:
            try:
                await asyncio.wait_for(self._worker_task, timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning("EmbeddingQueue worker did not stop in 10s, cancelling")
                self._worker_task.cancel()
        logger.info("EmbeddingQueue stopped")

    async def put(
        self,
        text: str,
        doc_id: str = "",
        scope: str = "/",
        type: str = "memory",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Queue an embedding request.

        If doc_id is empty, it's auto-generated from SHA256(scope + type + text[:50]).
        The main loop is never blocked — items are processed asynchronously.
        """
        if not doc_id:
            doc_id = hashlib.sha256(
                f"{scope}:{type}:{text[:50]}".encode()
            ).hexdigest()[:16]

        request = EmbedRequest(
            text=text,
            doc_id=doc_id,
            scope=scope,
            type=type,
            metadata=metadata or {},
        )
        await self._queue.put(request)
        adjust_embedding_queue_depth(1)

    async def flush(self) -> None:
        """Flush all pending items and wait for completion.

        Useful before shutdown or when caller needs guaranteed persistence.
        """
        if not self._running or not self._flush_event:
            return
        # Put a sentinel that triggers flush signal
        await self._queue.put(None)  # type: ignore[arg-type]
        # Wait for worker to process all items before this sentinel
        self._flush_event.clear()
        await asyncio.wait_for(self._flush_event.wait(), timeout=15.0)

    def pending_count(self) -> int:
        """Number of items waiting in the queue."""
        return self._queue.qsize()

    async def _worker_loop(self) -> None:
        """Background worker: collect items, batch encode, batch save."""
        batch: list[EmbedRequest] = []

        while self._running or not self._queue.empty():
            try:
                # Wait for first item (or sentinel)
                item = await asyncio.wait_for(
                    self._queue.get(), timeout=max(self._batch_timeout_ms / 1000.0, 0.1)
                )
            except asyncio.TimeoutError:
                # Timeout with no items — process whatever we have
                if batch:
                    await self._process_batch(batch)
                    batch = []
                continue

            # Sentinel (None) = stop signal or flush trigger
            if item is None:
                if batch:
                    await self._process_batch(batch)
                    batch = []
                # Signal flush completion
                if self._flush_event:
                    self._flush_event.set()
                if not self._running:
                    # Final sentinel — drain remaining items
                    while not self._queue.empty():
                        remaining = self._queue.get_nowait()
                        if remaining is not None:
                            batch.append(remaining)
                    if batch:
                        await self._process_batch(batch)
                    return
                continue

            batch.append(item)

            # Process if batch is full
            if len(batch) >= self._batch_size:
                await self._process_batch(batch)
                batch = []

        # Final drain
        if batch:
            await self._process_batch(batch)

    async def _process_batch(self, batch: list[EmbedRequest]) -> None:
        """Encode a batch of texts and save to vector backend."""
        if not batch:
            return

        texts = [req.text for req in batch]
        batch_size = len(batch)
        t0 = time.monotonic()
        logger.debug("Processing embedding batch of %d items", batch_size)

        try:
            # Batch encode (much faster than single-item)
            embeddings = await self._batch_encode(texts)

            # Save each item to vector backend
            for req, embedding in zip(batch, embeddings):
                try:
                    meta = {**req.metadata, "scope": req.scope, "type": req.type}
                    # Use async backend if available
                    if hasattr(self._backend, "save_async"):
                        await self._backend.save_async(
                            doc_id=req.doc_id,
                            content=req.text[:5000],
                            embedding=embedding,
                            metadata=meta,
                        )
                    else:
                        self._backend.save(
                            doc_id=req.doc_id,
                            content=req.text[:5000],
                            embedding=embedding,
                            metadata=meta,
                        )
                except Exception as exc:
                    logger.debug("Vector save failed for %s: %s", req.doc_id, exc)

        except Exception as exc:
            logger.warning("Batch embedding failed (%d items): %s", len(batch), exc)
        finally:
            adjust_embedding_queue_depth(-batch_size)
            elapsed = time.monotonic() - t0
            record_embedding_flush(elapsed, batch_size)
            logger.debug("Batch flush took %.2fs (%d items)", elapsed, batch_size)

    async def _batch_encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of texts using the embedding cache.

        The cache handles individual lookups (LRU/SQLite hits avoid re-encode).
        For uncached items, we try batch-encode with sentence-transformers.
        """
        embeddings: list[list[float]] = []
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        # Check cache for each text
        for i, text in enumerate(texts):
            cached = self._cache.get(text)
            if cached is not None:
                embeddings.append(cached)
            else:
                embeddings.append([])  # placeholder
                uncached_indices.append(i)
                uncached_texts.append(text)

        # Batch-encode uncached items
        if uncached_texts:
            batch_results = await self._batch_encode_raw(uncached_texts)
            for idx, result in zip(uncached_indices, batch_results):
                embeddings[idx] = result
                # Store in cache for future lookups
                self._cache.put(texts[idx], result)

        return embeddings

    async def _batch_encode_raw(self, texts: list[str]) -> list[list[float]]:
        """Raw batch encode without cache. Uses sentence-transformers batch API."""
        if not texts:
            return []

        # Try async embed function
        if self._cache._embed_fn_async is not None:
            results = []
            for text in texts:
                result = await self._cache._embed_fn_async(text)
                if isinstance(result, list):
                    results.append(result)
                else:
                    results.append([0.0] * 384)
            return results

        # Try sync embed function (batch not supported, call individually)
        if self._cache._embed_fn is not None:
            results = []
            for text in texts:
                result = self._cache._embed_fn(text)
                if isinstance(result, list):
                    results.append(result)
                else:
                    results.append([0.0] * 384)
            return results

        # Try sentence-transformers (lazy import, batch encode)
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            # Batch encode — this is where the 5-10x speedup comes from
            vectors = model.encode(texts, batch_size=len(texts), show_progress_bar=False)
            return [v.tolist() for v in vectors]
        except ImportError:
            logger.warning("No embedding function available for batch encode")
            return [[0.0] * 384 for _ in texts]
        except Exception as exc:
            logger.warning("Batch encode failed: %s", exc)
            return [[0.0] * 384 for _ in texts]


# Global singleton (set by bootstrap, used by all call sites)
_global_queue: EmbeddingQueue | None = None


def get_embedding_queue() -> EmbeddingQueue | None:
    """Get the global EmbeddingQueue instance (or None if not started)."""
    return _global_queue


def set_embedding_queue(queue: EmbeddingQueue | None) -> None:
    """Set the global EmbeddingQueue instance."""
    global _global_queue
    _global_queue = queue