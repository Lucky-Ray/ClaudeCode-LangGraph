"""SSE transport for HarnessEvent streams."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from cc.events import HarnessEvent


def event_to_sse(event: HarnessEvent) -> dict[str, object]:
    """Convert a harness event into an SSE payload."""
    return {"type": event.kind.value, "data": event.to_dict()}


async def event_stream_to_sse(event_stream: AsyncIterator[HarnessEvent]) -> AsyncIterator[str]:
    """Serialize a HarnessEvent stream into SSE frames."""
    async for event in event_stream:
        frame = event_to_sse(event)
        yield f"event: {frame['type']}\ndata: {json.dumps(frame['data'], ensure_ascii=False)}\n\n"
