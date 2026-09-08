"""RAGTool — retrieval-augmented generation tool for CC agent.

Uses PgVectorBackend (PostgreSQL + pgvector) as primary vector store,
with ESVectorBackend for full-text search and ChromaVectorBackend
for CI/testing. The tool allows the agent to search its knowledge
base for relevant context.

Input: query text + optional scope filter
Output: top-k relevant memory snippets as formatted text

Activated when CC_RAG_ENABLED=1. Default: not registered (zero overhead).
"""

from __future__ import annotations

import logging
from typing import Any

from cc.langgraph.tools_base import CCBaseTool

logger = logging.getLogger(__name__)


class RAGTool(CCBaseTool):
    """Search the vector knowledge base for relevant context.

    The agent can call this tool to retrieve memories or documents
    that match its current task, providing context-aware retrieval
    without requiring the full conversation history.
    """

    name: str = "rag_search"
    description: str = (
        "Search the knowledge base for relevant information. "
        "Provide a query and optionally a scope to filter results."
    )

    def __init__(
        self,
        vector_backend: Any | None = None,
        embedding_cache: Any | None = None,
        k: int = 5,
    ) -> None:
        super().__init__()
        self._vector_backend = vector_backend
        self._embedding_cache = embedding_cache
        self._k = k

    def _run(self, query: str, scope: str | None = None, **kwargs: Any) -> str:
        """Sync wrapper — delegates to _arun via asyncio.run."""
        import asyncio
        return asyncio.run(self._arun(query=query, scope=scope, **kwargs))

    async def _arun(self, query: str, scope: str | None = None, **kwargs: Any) -> str:
        """Execute RAG search: embed query → vector search → format results."""
        if self._vector_backend is None:
            return "RAG not available: vector backend not configured"

        # Get query embedding (use cache to avoid redundant embed calls)
        if self._embedding_cache is not None:
            query_embedding = await self._embedding_cache.embed(query)
            results = self._vector_backend.search(
                query_embedding=query_embedding, k=self._k, scope=scope,
            )
            return self._format_results(results)

        # No embedding cache — try keyword search if backend supports query_text,
        # otherwise fall back to zero-vector similarity search
        try:
            results = self._vector_backend.search(
                query_text=query, k=self._k, scope=scope,
            )
            return self._format_results(results)
        except TypeError:
            # Backend doesn't support query_text — use zero-vector fallback
            zero_vec = [0.0] * 384
            results = self._vector_backend.search(
                query_embedding=zero_vec, k=self._k, scope=scope,
            )
            return self._format_results(results)

    def _format_results(self, results: list[dict[str, Any]]) -> str:
        """Format search results as readable text for the agent."""
        if not results:
            return "No relevant results found."

        lines = [f"Found {len(results)} relevant entries:"]
        for i, entry in enumerate(results):
            content = entry.get("content", "")
            distance = entry.get("distance")
            metadata = entry.get("metadata", {})

            # Truncate long content
            if len(content) > 500:
                content = content[:500] + "..."

            similarity = ""
            if distance is not None:
                # Convert distance to similarity (1 - distance for cosine)
                similarity = f" (similarity: {1 - distance:.2f})"

            scope_info = ""
            if metadata and metadata.get("scope"):
                scope_info = f" [scope: {metadata['scope']}]"

            lines.append(f"{i + 1}. {content}{similarity}{scope_info}")

        return "\n".join(lines)

    def is_concurrency_safe(self, tool_input: dict[str, Any] | None = None) -> bool:
        return True  # Read-only search, safe for concurrent execution