"""Map internal QueryEvent types to standard HarnessEvent.

This is the bridge between the agent engine (which yields QueryEvent)
and the transport layer (which consumes HarnessEvent).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cc.events.standard import EventKind, HarnessEvent

if TYPE_CHECKING:
    from cc.core.events import QueryEvent


def from_query_event(event: QueryEvent) -> HarnessEvent:
    """Convert a single internal QueryEvent to a HarnessEvent."""
    from cc.core.events import (
        CompactOccurred,
        ErrorEvent,
        FinalOutputReady,
        TextDelta,
        ThinkingDelta,
        ToolResultReady,
        ToolUseStart,
        TurnComplete,
    )

    if isinstance(event, TextDelta):
        return HarnessEvent.text_delta(event.text)

    if isinstance(event, ThinkingDelta):
        return HarnessEvent.thinking_delta(event.text)

    if isinstance(event, ToolUseStart):
        return HarnessEvent.tool_start(
            tool_name=event.tool_name,
            tool_id=event.tool_id,
            input=event.input,
        )

    if isinstance(event, ToolResultReady):
        return HarnessEvent.tool_result(
            tool_id=event.tool_id,
            content=event.content,
            is_error=event.is_error,
        )

    if isinstance(event, TurnComplete):
        return HarnessEvent.turn_complete(
            stop_reason=event.stop_reason,
            input_tokens=event.usage.input_tokens,
            output_tokens=event.usage.output_tokens,
            cache_creation_input_tokens=event.usage.cache_creation_input_tokens,
            cache_read_input_tokens=event.usage.cache_read_input_tokens,
        )

    if isinstance(event, FinalOutputReady):
        return HarnessEvent.final_output(event.final_output.to_dict())

    if isinstance(event, CompactOccurred):
        return HarnessEvent.compact_occurred(event.summary_preview)

    if isinstance(event, ErrorEvent):
        return HarnessEvent.error(
            message=event.message,
            is_recoverable=event.is_recoverable,
        )

    # Fallback for unknown event types
    return HarnessEvent(
        kind=EventKind.ERROR,
        payload={"message": f"Unknown event type: {type(event).__name__}"},
    )


def from_query_events(events: list[QueryEvent]) -> list[HarnessEvent]:
    """Batch convert multiple QueryEvents."""
    return [from_query_event(e) for e in events]
