"""High-level runtime wrapper for the LangGraph agent."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from cc.core.events import QueryEvent
from cc.langgraph.stream_bridge import stream_graph_events

logger = logging.getLogger(__name__)


async def run_query(
    graph: Any,
    messages: list[Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run a single query through the graph and return the final state.

    High-level wrapper for non-streaming invocation.
    """
    result = await graph.ainvoke(
        {"messages": messages},
        config=config,
    )
    return result


async def stream_query(
    graph: Any,
    messages: list[Any],
    config: dict[str, Any],
) -> AsyncIterator[QueryEvent]:
    """Stream query execution as QueryEvent instances.

    This is the main entry point for the REPL to call the agent.
    It replaces the old `async for event in query_loop(...)` pattern.
    """
    async for event in stream_graph_events(
        graph,
        input_data={"messages": messages},
        config=config,
    ):
        yield event
