"""Bridge between LangGraph astream_events and QueryEvent stream."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from cc.core.events import (
    CompactOccurred,
    ErrorEvent,
    QueryEvent,
    TextDelta,
    ThinkingDelta,
    ToolResultReady,
    ToolUseStart,
    TurnComplete,
)

logger = logging.getLogger(__name__)


async def stream_graph_events(
    graph: Any,
    input_data: dict[str, Any],
    config: dict[str, Any],
) -> AsyncIterator[QueryEvent]:
    """Stream graph execution events as QueryEvent instances.

    Bridges LangGraph's astream_events() to the existing QueryEvent
    stream format that the UI renderer expects.

    Event mapping:
    - on_chat_model_stream (content) -> TextDelta
    - on_chat_model_stream (thinking) -> ThinkingDelta
    - on_tool_start -> ToolUseStart
    - on_tool_end -> ToolResultReady
    - on_chain_end (graph) -> TurnComplete
    """
    async for event in graph.astream_events(
        input_data,
        config=config,
        version="v2",
    ):
        kind = event["event"]

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            # Text content
            if chunk.content and isinstance(chunk.content, str):
                yield TextDelta(text=chunk.content)
            # Tool call chunks
            if hasattr(chunk, "tool_call_chunks") and chunk.tool_call_chunks:
                for tc_chunk in chunk.tool_call_chunks:
                    if tc_chunk.get("name"):
                        yield ToolUseStart(
                            tool_name=tc_chunk["name"],
                            tool_id=tc_chunk.get("id", ""),
                            input={},
                        )
            # Thinking content (from additional_kwargs)
            thinking = chunk.additional_kwargs.get("thinking", "")
            if thinking:
                yield ThinkingDelta(thinking=thinking)

        elif kind == "on_chat_model_end":
            response = event["data"]["output"]
            # Finalize turn
            stop_reason = response.response_metadata.get("stop_reason", "end_turn")
            usage = _extract_usage_from_response(response)
            yield TurnComplete(stop_reason=stop_reason, usage=usage)

        elif kind == "on_tool_start":
            tool_name = event["name"]
            tool_input = event["data"].get("input", {})
            yield ToolUseStart(
                tool_name=tool_name,
                tool_id="",
                input=tool_input,
            )

        elif kind == "on_tool_end":
            tool_output = event["data"].get("output")
            content = ""
            is_error = False
            if hasattr(tool_output, "content"):
                content = str(tool_output.content)[:500]
                is_error = getattr(tool_output, "status", "") == "error"
            yield ToolResultReady(
                tool_id="",
                content=content,
                is_error=is_error,
            )

        elif kind == "on_chain_end":
            # Graph completed
            pass

        elif kind == "on_chain_error":
            error = event["data"].get("error", "Unknown error")
            yield ErrorEvent(
                message=str(error),
                is_recoverable=False,
            )


def _extract_usage_from_response(response: Any) -> Any:
    """Extract Usage from ChatAnthropic response metadata."""
    from cc.models.messages import Usage

    usage_meta = response.response_metadata.get("usage", {})
    return Usage(
        input_tokens=usage_meta.get("input_tokens", 0),
        output_tokens=usage_meta.get("output_tokens", 0),
        cache_creation_input_tokens=usage_meta.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=usage_meta.get("cache_read_input_tokens", 0),
    )
