"""QueryEvent-to-SSE serialization bridge via the transport layer.

The SSE data payload is flattened from HarnessEvent so the frontend
can read it directly (e.g. data.text, data.tool_name) without
unpacking a nested payload field.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from cc.core.events import QueryEvent
from cc.events import from_query_event

# Map HarnessEvent kind values to frontend-expected event type names.
# The frontend store uses: text_delta, thinking_delta, tool_use_start,
# tool_result_ready, turn_complete, compact_occurred, error_event.
_KIND_TO_SSE_TYPE = {
    "text_delta": "text_delta",
    "thinking_delta": "thinking_delta",
    "tool_start": "tool_use_start",
    "tool_result": "tool_result_ready",
    "final_output": "final_output",
    "turn_complete": "turn_complete",
    "compact_occurred": "compact_occurred",
    "error": "error_event",
    "input_required": "input_required",
}


async def event_stream_to_sse(event_stream: AsyncIterator[QueryEvent]) -> AsyncIterator[str]:
    """Convert a QueryEvent stream into SSE-formatted strings.

    Each SSE frame has:
      event: <frontend-expected type name>
      data: <flattened payload JSON>

    The payload is extracted from the HarnessEvent and sent directly,
    so the frontend handleEvent can read data.text, data.tool_name etc.
    without nesting.
    """
    async for query_event in event_stream:
        harness_event = from_query_event(query_event)
        sse_type = _KIND_TO_SSE_TYPE.get(harness_event.kind.value, harness_event.kind.value)
        # Flatten: send payload directly, not the full HarnessEvent envelope
        payload = harness_event.payload
        yield f"event: {sse_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
