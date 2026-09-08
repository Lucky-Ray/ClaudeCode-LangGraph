"""MemorySearchTool — vector-based search over conversation history and memories.

Replaces HistorySearchTool (ES-based, deprecated in Batch 31). Uses
VectorStorageBackend for semantic similarity search, enabling the agent
to find relevant past conversations, compact summaries, and stored memories.

Activated when CC_MEMORY_SEARCH_ENABLED=1. Default: not registered (zero overhead).
"""

from __future__ import annotations

import logging
from typing import Any

from cc.langgraph.tools_base import CCBaseTool
from cc.memory.budget import RagBudget, trim_evidence_items
from cc.memory.evidence import EvidencePack, evidence_from_memories
from cc.memory.planner import plan_rag_query
from cc.memory.retrieval import MemoryRetriever, multi_hop_retrieve
from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)


class MemorySearchTool(CCBaseTool):
    """Search conversation history and memories using vector similarity.

    The agent can call this tool to find related discussions from the current
    or previous sessions, including compact summaries and stored memories.
    Uses vector similarity (cosine distance) instead of keyword matching.
    """

    name: str = "memory_search"
    description: str = (
        "Search conversation history and memories for relevant past interactions. "
        "Provide a natural language query to find semantically matching turns, "
        "summaries, and stored memories. Optionally filter by scope."
    )

    def __init__(
        self,
        vector_backend: VectorStorageBackend | None = None,
        embedding_cache: EmbeddingCache | None = None,
        k: int = 5,
        min_score: float = 0.3,
    ) -> None:
        super().__init__()
        self._backend = vector_backend
        self._embed = embedding_cache
        self._k = k
        self._min_score = min_score

    def _run(self, query: str, scope: str | None = None, **kwargs: Any) -> str:
        """Sync wrapper — delegates to _arun."""
        import asyncio
        return asyncio.run(self._arun(query=query, scope=scope, **kwargs))

    async def _arun(self, query: str, scope: str | None = None, **kwargs: Any) -> str:
        """Execute memory search via vector similarity."""
        payload = await self.ainvoke_with_metadata({"query": query, "scope": scope, **kwargs})
        return str(payload.get("content", ""))

    async def ainvoke_with_metadata(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute search and return structured evidence metadata for audit/UI."""
        query = str(tool_input.get("query", ""))
        scope = tool_input.get("scope")
        if self._backend is None or self._embed is None:
            return {
                "content": "Memory search not available: vector backend or embedding cache not configured",
                "metadata": {"is_error": True},
            }

        try:
            from cc.config import get_config

            cfg = get_config()
            raw_results = await self._direct_search_results(query, scope)
            budget = RagBudget.from_config(cfg)
            plan = plan_rag_query(query, max_hops=budget.max_hops)
            retriever = MemoryRetriever(
                vector_backend=self._backend,
                embedding_cache=self._embed,
                strategy=str(tool_input.get("strategy") or "vector"),
                decay_enabled=getattr(cfg, "memory_decay_enabled", True),
                use_rerank=getattr(cfg, "rag_use_rerank", False),
            )
            memories, hops = await multi_hop_retrieve(
                retriever,
                query,
                str(scope or getattr(cfg, "rag_scope", "") or ""),
                top_k=self._k,
                max_hops=budget.max_hops,
                max_tokens=budget.max_tokens,
                min_score=self._min_score,
                plan=plan,
            )
            if not memories:
                return {
                    "content": self._format_results(raw_results),
                    "metadata": {
                        "rag": {
                            "query_plan": plan.to_dict(),
                            "evidence_pack": EvidencePack(hops=hops).to_dict(),
                            "evidence_count": 0,
                        }
                    },
                }
            evidence_items = evidence_from_memories(memories)
            evidence_items, truncated = trim_evidence_items(evidence_items, budget.max_tokens)
            pack = EvidencePack(items=evidence_items, hops=hops, truncated=truncated)
            return {
                "content": self._format_memories(memories),
                "metadata": {
                    "rag": {
                        "query_plan": plan.to_dict(),
                        "evidence_pack": pack.to_dict(),
                        "evidence_count": len(evidence_items),
                    }
                },
            }
        except Exception as exc:
            logger.debug("Memory search failed: %s", exc)
            return {
                "content": f"Memory search error: {exc}",
                "metadata": {"is_error": True},
            }

    async def _direct_search_results(self, query: str, scope: str | None) -> list[dict[str, Any]]:
        """Run the original single-hop vector search to preserve legacy messages."""
        query_embedding = await self._embed.embed(query)  # type: ignore[union-attr]
        if hasattr(self._backend, "search_async"):
            return await self._backend.search_async(  # type: ignore[union-attr]
                query_embedding=query_embedding,
                k=self._k,
                scope=scope,
            )
        return self._backend.search(  # type: ignore[union-attr]
            query_embedding=query_embedding,
            k=self._k,
            scope=scope,
        )

    def _format_results(self, results: list[dict[str, Any]]) -> str:
        """Format search results as readable text for the agent."""
        if not results:
            return "No matching memories or history found."

        # Filter by minimum similarity (distance threshold)
        # pgvector cosine distance: lower = more similar
        # Convert distance to similarity: sim = 1 - distance
        filtered = []
        for r in results:
            distance = r.get("distance", 1.0)
            similarity = 1.0 - distance if distance is not None else 0.0
            if similarity >= self._min_score:
                filtered.append({**r, "similarity": similarity})

        if not filtered:
            return "No matching memories found above similarity threshold."

        lines = [f"Found {len(filtered)} relevant memories:"]
        for i, entry in enumerate(filtered):
            content = entry.get("content", "")
            metadata = entry.get("metadata", {})
            mtype = metadata.get("type", "unknown")
            sim = entry.get("similarity", 0.0)

            # Truncate long content
            if len(content) > 300:
                content = content[:300] + "..."

            # Label based on type
            type_label = {
                "compact_summary": "compact summary",
                "turn": metadata.get("role", "conversation turn"),
                "memory": "stored memory",
            }.get(mtype, mtype)

            lines.append(
                f"{i + 1}. [{type_label}] {content} (score: {sim:.2f})"
            )

        return "\n".join(lines)

    def _format_memories(self, memories: list[Any]) -> str:
        """Format Memory objects as readable text for the agent."""
        if not memories:
            return "No matching memories or history found."
        lines = [f"Found {len(memories)} relevant memories:"]
        for i, memory in enumerate(memories):
            content = str(getattr(memory, "content", ""))
            if len(content) > 300:
                content = content[:300] + "..."
            mtype = str(getattr(memory, "type", "memory"))
            metadata = dict(getattr(memory, "metadata", {}) or {})
            type_label = {
                "compact_summary": "compact summary",
                "turn": metadata.get("role", "conversation turn"),
                "memory": "stored memory",
            }.get(mtype, mtype)
            score = float(getattr(memory, "score", 0.0) or 0.0)
            lines.append(f"{i + 1}. [{type_label}] {content} (score: {score:.2f})")
        return "\n".join(lines)

    def is_concurrency_safe(self, tool_input: dict[str, Any] | None = None) -> bool:
        return True  # Read-only search