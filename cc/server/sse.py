"""QueryEvent-to-SSE serialization bridge.

Converts the AsyncIterator[QueryEvent] from stream_graph_events() into
SSE frames that the frontend can consume via EventSource or fetch.

Each SSE frame follows the standard format:
    event: <event_type>\\n
    data: <json_payload>\\n
    \\n
"""

from __future__ import annotations

import json
from dataclasses import asdict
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

_EVENT_TYPE_MAP: dict[type, str] = {
    TextDelta: "text_delta",
    ThinkingDelta: "thinking_delta",
    ToolUseStart: "tool_use_start",
    ToolResultReady: "tool_result_ready",
    CompactOccurred: "compact_occurred",
    TurnComplete: "turn_complete",
    ErrorEvent: "error_event",
}


def event_to_sse(event: QueryEvent) -> dict[str, Any]:
    """Convert a QueryEvent to an SSE-compatible dict with type and data."""
    event_type = _EVENT_TYPE_MAP.get(type(event), "unknown")
    payload = asdict(event)
    return {"type": event_type, "data": payload}


async def event_stream_to_sse(event_stream: AsyncIterator[QueryEvent]) -> AsyncIterator[str]:
    """Convert an async QueryEvent stream into SSE-formatted strings.

    Yields one SSE frame per QueryEvent, ready to be sent via StreamingResponse.
    """
    async for event in event_stream:
        frame = event_to_sse(event)
        yield f"event: {frame['type']}\ndata: {json.dumps(frame['data'], ensure_ascii=False)}\n\n"
