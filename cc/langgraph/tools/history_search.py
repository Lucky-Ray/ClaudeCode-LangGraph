"""DEPRECATED: HistorySearchTool — will be replaced by MemorySearchTool (Batch 31).

This tool is preserved for backward compatibility but no longer registered
in build_tool_list. See cc/langgraph/tools/memory_search.py for the replacement.
"""

from __future__ import annotations

import logging
from typing import Any

from cc.langgraph.tools_base import CCBaseTool

logger = logging.getLogger(__name__)


class HistorySearchTool(CCBaseTool):
    """Search conversation history for relevant past interactions.

    The agent can call this tool to find related discussions from the current
    or previous sessions, including compact summaries of older conversations.
    """

    name: str = "history_search"
    description: str = (
        "Search conversation history for relevant past interactions. "
        "Provide a keyword query to find matching turns and summaries. "
        "Optionally filter by session_id or project."
    )

    def __init__(
        self,
        es_client: Any | None = None,
        k: int = 10,
    ) -> None:
        super().__init__()
        self._es_client = es_client
        self._k = k

    def _run(self, query: str, session_id: str | None = None, project: str | None = None, **kwargs: Any) -> str:
        """Sync wrapper — delegates to _arun."""
        import asyncio
        return asyncio.run(self._arun(query=query, session_id=session_id, project=project, **kwargs))

    async def _arun(self, query: str, session_id: str | None = None, project: str | None = None, **kwargs: Any) -> str:
        """Execute history search via ES full-text query."""
        if self._es_client is None or not self._es_client.available:
            return "History search not available: ES client not configured"

        results = self._es_client.search_conversation(
            query=query,
            session_id=session_id,
            project_hash=project,
            limit=self._k,
        )

        return self._format_results(results)

    def _format_results(self, results: list[dict[str, Any]]) -> str:
        """Format search results as readable text for the agent."""
        if not results:
            return "No matching history found."

        lines = [f"Found {len(results)} history matches:"]
        for i, entry in enumerate(results):
            role = entry.get("role", "unknown")
            content = entry.get("content", "")
            session = entry.get("session_id", "")
            timestamp = entry.get("timestamp", "")
            score = entry.get("score", 0.0)

            # Truncate long content
            if len(content) > 300:
                content = content[:300] + "..."

            # Compact summaries get a special label
            role_label = "compact summary" if role == "compact_summary" else role

            lines.append(
                f"{i + 1}. [{role_label}] {content}"
                f" (session: {session}, score: {score:.2f})"
            )

        return "\n".join(lines)

    def is_concurrency_safe(self, tool_input: dict[str, Any] | None = None) -> bool:
        return True  # Read-only search
