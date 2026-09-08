"""Memory retriever — RAG-based on-demand memory retrieval with budget control.

Replaces the old "full injection" model where all memories were stuffed
into system prompt. Now:
- user/feedback memories → full injection (small volume, always relevant)
- project/reference memories + history snippets → RAG top-K retrieval
  (large volume, only inject what's relevant to current task)

Budget control:
- Hard token limit (rag_memory_max_tokens, default 1500)
- Type-weighted scoring (feedback > user > project > reference)
- Score accumulation truncation (stop adding when budget exceeded)

Retrieval strategies (Batch 37):
- vector: pure vector similarity search
- keyword: keyword/ILIKE matching (for filenames, identifiers)
- hybrid: vector + keyword dual-path → RRF fusion (best of both worlds)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Literal

from cc.memory.keyword import keyword_search
from cc.memory.ranker import rrf_fusion, apply_decay
from cc.memory.rerank import rerank_results
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import VectorStorageBackend
from cc.memory.planner import RagQueryPlan, plan_rag_query

logger = logging.getLogger(__name__)


class Memory:
    """A single retrieved memory item."""

    id: str
    content: str
    type: str        # user/feedback/project/reference/turn/compact_summary
    scope: str
    score: float     # similarity score
    metadata: dict[str, Any]

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def token_estimate(self) -> int:
        """Rough token estimate: ~4 chars per token."""
        return len(self.content) // 4 + 1


class MemoryRetriever:
    """Retrieve memories via vector similarity with type filtering and budget control.

    Supports three retrieval strategies:
    - "vector": pure vector similarity (original behavior)
    - "keyword": keyword/ILIKE matching for exact literals
    - "hybrid": concurrent vector + keyword search → RRF fusion

    Usage:
        retriever = MemoryRetriever(vector_backend=backend, embedding_cache=cache)
        memories = await retriever.retrieve(
            query="auth bug fix",
            scope="/alice/proj1",
            top_k=5,
            types=["project", "reference"],
            max_tokens=1500,
            strategy="hybrid",
        )
    """

    def __init__(
        self,
        vector_backend: VectorStorageBackend,
        embedding_cache: EmbeddingCache,
        strategy: Literal["vector", "keyword", "hybrid"] = "vector",
        decay_enabled: bool = True,
        use_rerank: bool = False,
    ) -> None:
        self._backend = vector_backend
        self._embed = embedding_cache
        self._strategy = strategy
        self._decay_enabled = decay_enabled
        self._use_rerank = use_rerank

    async def retrieve(
        self,
        query: str,
        scope: str,
        top_k: int = 5,
        types: list[str] | None = None,
        max_tokens: int = 1500,
        min_score: float = 0.3,
        strategy: Literal["vector", "keyword", "hybrid"] | None = None,
    ) -> list[Memory]:
        """Retrieve relevant memories.

        Args:
            query: Natural language query (typically from recent user messages).
            scope: Scope string for filtering ("/{user_id}/{project_hash}").
            top_k: Maximum candidates to retrieve from vector backend.
            types: Filter by memory type (None = all types).
            max_tokens: Hard token budget for accumulated results.
            min_score: Minimum similarity score threshold.
            strategy: Override retrieval strategy (None = use constructor default).

        Returns:
            List of Memory objects, sorted by score, within token budget.
        """
        effective_strategy = strategy or self._strategy

        if effective_strategy == "hybrid":
            return await self._retrieve_hybrid(query, scope, top_k, types, max_tokens, min_score)
        elif effective_strategy == "keyword":
            return await self._retrieve_keyword(query, scope, top_k, types, max_tokens, min_score)
        else:
            return await self._retrieve_vector(query, scope, top_k, types, max_tokens, min_score)

    async def _retrieve_vector(
        self,
        query: str,
        scope: str,
        top_k: int,
        types: list[str] | None,
        max_tokens: int,
        min_score: float,
    ) -> list[Memory]:
        """Pure vector similarity retrieval (original behavior)."""
        try:
            query_embedding = await self._embed.embed(query)

            # Search vector backend (retrieve more candidates than we'll inject)
            search_k = top_k * 3  # Get 3x candidates, then filter and truncate
            if hasattr(self._backend, "search_async"):
                results = await self._backend.search_async(
                    query_embedding=query_embedding,
                    k=search_k,
                    scope=scope,
                )
            else:
                results = self._backend.search(
                    query_embedding=query_embedding,
                    k=search_k,
                    scope=scope,
                )
        except Exception as exc:
            logger.warning("Memory retrieval failed: %s", exc)
            return []

        # Apply time decay to raw search results (Batch 39)
        if self._decay_enabled:
            results = apply_decay(results, decay_enabled=True)

        # Apply cross-encoder reranking (Batch 40)
        if self._use_rerank:
            results = rerank_results(query, results, top_k=top_k, use_rerank=True)

        # Convert results to Memory objects
        memories = []
        for r in results:
            metadata = r.get("metadata", {})
            mtype = metadata.get("type", "unknown")
            distance = r.get("distance", 1.0)
            similarity = 1.0 - distance if distance is not None else 0.0

            # Skip below threshold
            if similarity < min_score:
                continue

            # Filter by type
            if types and mtype not in types:
                continue

            memories.append(Memory(
                id=r.get("id", ""),
                content=r.get("content", ""),
                type=mtype,
                scope=metadata.get("scope", ""),
                score=similarity,
                metadata=metadata,
            ))

        # Sort by score (descending)
        memories.sort(key=lambda m: m.score, reverse=True)

        # Budget truncation: accumulate until max_tokens exceeded
        selected = []
        token_budget = 0
        for m in memories:
            est = m.token_estimate()
            if token_budget + est > max_tokens:
                break
            selected.append(m)
            token_budget += est

        # Fire-and-forget: update last_used_at for retrieved memories (Batch 39)
        _touch_last_used(selected)

        return selected

    async def _retrieve_keyword(
        self,
        query: str,
        scope: str,
        top_k: int,
        types: list[str] | None,
        max_tokens: int,
        min_score: float,
    ) -> list[Memory]:
        """Keyword-only retrieval (exact/ILIKE matching)."""
        results = keyword_search(query, scope=scope, k=top_k * 3, backend=self._backend)

        memories = []
        for r in results:
            metadata = r.get("metadata", {})
            mtype = metadata.get("type", "unknown")
            distance = r.get("distance", 0.5)
            similarity = 1.0 - distance

            if similarity < min_score:
                continue

            if types and mtype not in types:
                continue

            memories.append(Memory(
                id=r.get("id", ""),
                content=r.get("content", ""),
                type=mtype,
                scope=metadata.get("scope", ""),
                score=similarity,
                metadata=metadata,
            ))

        memories.sort(key=lambda m: m.score, reverse=True)
        return _budget_truncate(memories, max_tokens)

    async def _retrieve_hybrid(
        self,
        query: str,
        scope: str,
        top_k: int,
        types: list[str] | None,
        max_tokens: int,
        min_score: float,
    ) -> list[Memory]:
        """Hybrid retrieval: vector + keyword → RRF fusion.

        Concurrently runs both vector and keyword searches, then fuses
        results using Reciprocal Rank Fusion (RRF).
        """
        search_k = top_k * 3

        # Run both searches concurrently
        vector_task = asyncio.create_task(
            self._vector_search(query, scope, search_k)
        )
        keyword_task = asyncio.create_task(
            asyncio.to_thread(keyword_search, query, scope, search_k, self._backend)
        )

        vector_results, keyword_results = await asyncio.gather(
            vector_task, keyword_task, return_exceptions=True
        )

        # Handle exceptions — treat failed path as empty results
        if isinstance(vector_results, Exception):
            logger.warning("Hybrid vector search failed: %s", vector_results)
            vector_results = []
        if isinstance(keyword_results, Exception):
            logger.warning("Hybrid keyword search failed: %s", keyword_results)
            keyword_results = []

        # Fuse via RRF
        fused = rrf_fusion([vector_results, keyword_results])

        # Convert fused results to Memory objects
        memories = []
        for r in fused:
            metadata = r.get("metadata", {})
            mtype = metadata.get("type", "unknown")
            distance = r.get("distance", 0.5)
            # For RRF results, score = rrf_score (higher = better)
            # Convert to similarity for consistency
            rrf_score = r.get("rrf_score", 0.0)
            # Normalize: rrf_score ranges ~0.01-0.03; map to 0.5-1.0
            similarity = min(1.0, 0.5 + rrf_score * 50)

            # Also consider distance-based similarity for items that only appeared
            # in one list (RRF score is low but the item may be highly relevant)
            if "source_scores" in r:
                max_source = max(r["source_scores"].values()) if r["source_scores"] else 0.0
                # Blend: 70% RRF-normalized + 30% distance-based
                dist_similarity = 1.0 - distance
                similarity = 0.7 * similarity + 0.3 * dist_similarity

            if similarity < min_score:
                continue

            if types and mtype not in types:
                continue

            memories.append(Memory(
                id=r.get("id", ""),
                content=r.get("content", ""),
                type=mtype,
                scope=metadata.get("scope", ""),
                score=similarity,
                metadata=metadata,
            ))

        # Sort by blended score (descending)
        memories.sort(key=lambda m: m.score, reverse=True)
        return _budget_truncate(memories, max_tokens)

    async def _vector_search(
        self,
        query: str,
        scope: str,
        k: int,
    ) -> list[dict[str, Any]]:
        """Run vector similarity search, returning raw results."""
        query_embedding = await self._embed.embed(query)
        if hasattr(self._backend, "search_async"):
            return await self._backend.search_async(
                query_embedding=query_embedding, k=k, scope=scope,
            )
        return self._backend.search(
            query_embedding=query_embedding, k=k, scope=scope,
        )


async def multi_hop_retrieve(
    retriever: MemoryRetriever,
    query: str,
    scope: str,
    *,
    top_k: int = 5,
    max_hops: int = 2,
    max_tokens: int = 1500,
    min_score: float = 0.3,
    types: list[str] | None = None,
    strategy: Literal["vector", "keyword", "hybrid"] | None = None,
    plan: RagQueryPlan | None = None,
) -> tuple[list[Memory], list[dict[str, Any]]]:
    """Retrieve memories over up to two hops with deduplication and trace output."""
    effective_plan = plan or plan_rag_query(query, max_hops=max_hops)
    hop_limit = max(1, min(max_hops, effective_plan.max_hops))
    hop_queries = [query]
    selected: list[Memory] = []
    seen: set[str] = set()
    hops: list[dict[str, Any]] = []

    for hop_index in range(hop_limit):
        hop_query = hop_queries[hop_index]
        remaining_tokens = max_tokens - sum(item.token_estimate() for item in selected)
        if remaining_tokens <= 0:
            break
        memories = await retriever.retrieve(
            query=hop_query,
            scope=scope,
            top_k=top_k,
            types=types or effective_plan.memory_types,
            max_tokens=remaining_tokens,
            min_score=min_score,
            strategy=strategy,
        )
        added = 0
        for memory in memories:
            key = memory.id or f"{memory.scope}:{memory.content[:80]}"
            if key in seen:
                continue
            seen.add(key)
            selected.append(memory)
            added += 1
        hops.append({
            "hop": hop_index + 1,
            "query": hop_query,
            "result_count": len(memories),
            "added_count": added,
            "remaining_tokens": max(0, max_tokens - sum(item.token_estimate() for item in selected)),
        })
        if hop_index == 0 and hop_limit > 1:
            next_query = _derive_second_hop_query(query, selected, effective_plan)
            if next_query and next_query not in hop_queries:
                hop_queries.append(next_query)
            else:
                break
    return selected, hops


def _derive_second_hop_query(query: str, memories: list[Memory], plan: RagQueryPlan) -> str:
    terms = list(plan.query_terms)
    for memory in memories[:3]:
        terms.extend(str(getattr(memory, "type", "")).split())
        terms.extend(str(getattr(memory, "metadata", {}).get("name", "")).split())
    terms = [term for term in terms if len(term) >= 3]
    if not terms:
        return ""
    return f"{query} {' '.join(list(dict.fromkeys(terms))[:6])}"


def _budget_truncate(memories: list[Memory], max_tokens: int) -> list[Memory]:
    """Truncate memory list to fit within token budget."""
    selected = []
    token_budget = 0
    for m in memories:
        est = m.token_estimate()
        if token_budget + est > max_tokens:
            break
        selected.append(m)
        token_budget += est
    return selected


def _touch_last_used(memories: list[Memory]) -> None:
    """Fire-and-forget update of last_used_at for retrieved memories.

    Non-blocking: updates happen in background and don't affect retrieval.
    Uses SQLAlchemy async if available, otherwise skips (no DB session).
    """
    import asyncio
    from datetime import datetime, UTC

    now_str = datetime.now(UTC).isoformat()
    for m in memories[:5]:  # Only touch top-5 to avoid excessive DB writes
        if not m.id:
            continue
        try:
            async def _update(doc_id: str) -> None:
                from sqlalchemy import text
                from cc.storage.vector_backend import PgVectorBackend

                backend = None
                try:
                    from cc.bootstrap import get_embedding_queue
                    eq = get_embedding_queue()
                    if eq and hasattr(eq, '_vector_backend') and isinstance(eq._vector_backend, PgVectorBackend):
                        backend = eq._vector_backend
                except Exception:
                    pass

                if backend and hasattr(backend, '_session_factory') and backend._session_factory:
                    async with backend._session_factory() as session:
                        await session.execute(
                            text("UPDATE vector_memory SET metadata = jsonb_set(metadata, '{last_used_at}', :now) WHERE id = :id"),
                            {"id": doc_id, "now": f'"{now_str}"'},
                        )
                        await session.commit()

            asyncio.create_task(_update(m.id))
        except Exception:
            pass  # Non-critical — fire-and-forget