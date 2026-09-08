"""Bridge between LangGraph astream_events and QueryEvent stream.

Also publishes HarnessEvent to EventBus for tracing/audit/transport subscribers.
The event bus is optional — default NullBus has zero overhead.

Collects TTFT/TBT metrics for LLM performance monitoring.
"""

from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

from cc.core.events import (
    CompactOccurred,
    ErrorEvent,
    FinalOutputReady,
    QueryEvent,
    TextDelta,
    ThinkingDelta,
    ToolResultReady,
    ToolUseStart,
    TurnComplete,
)
from cc.events.bus import EventBus, NullBus
from cc.events.standard import HarnessEvent, EventKind
from cc.events.mapper import from_query_event

logger = logging.getLogger(__name__)

# Global event bus — NullBus by default (zero overhead).
# Set to a real EventBus by bootstrap when tracing/audit is enabled.
_event_bus: EventBus | NullBus = NullBus()


def set_event_bus(bus: EventBus | NullBus) -> None:
    """Set the global event bus. Called by bootstrap."""
    global _event_bus
    _event_bus = bus


def get_event_bus() -> EventBus | NullBus:
    """Get the current global event bus."""
    return _event_bus


async def stream_graph_events(
    graph: Any,
    input_data: dict[str, Any],
    config: dict[str, Any],
    final_messages: list[Any] | None = None,
) -> AsyncIterator[QueryEvent]:
    """Stream graph execution events as QueryEvent instances.

    Bridges LangGraph's astream_events() to the existing QueryEvent
    stream format that the UI renderer expects.

    If final_messages is provided, it will be populated with the
    AIMessage objects from each on_chat_model_end event, allowing
    the caller to save the session without relying on get_state().

    Event mapping:
    - on_chat_model_stream (content) -> TextDelta
    - on_chat_model_stream (thinking) -> ThinkingDelta
    - on_tool_start -> ToolUseStart
    - on_tool_end -> ToolResultReady
    - on_chain_end (graph) -> TurnComplete
    """
    # TTFT/TBT tracking state
    _turn_start_time: float | None = None
    _first_chunk_time: float | None = None
    _chunk_timestamps: list[float] | None = None

    async for event in graph.astream_events(
        input_data,
        config=config,
        version="v2",
    ):
        kind = event["event"]

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]

            # TTFT: record time of first content chunk
            if not _turn_start_time:
                _turn_start_time = time.perf_counter()
                _first_chunk_time = _turn_start_time
                _chunk_timestamps = [_turn_start_time]
            elif _chunk_timestamps is not None:
                _chunk_timestamps.append(time.perf_counter())
            # Text content — handle both str (Anthropic) and list[dict] (Fireworks/compatible APIs)
            if chunk.content:
                if isinstance(chunk.content, str):
                    ev = TextDelta(text=chunk.content)
                    yield ev
                    _publish(ev)
                elif isinstance(chunk.content, list):
                    for block in chunk.content:
                        if isinstance(block, dict):
                            if block.get("type") == "text" and block.get("text"):
                                ev = TextDelta(text=block["text"])
                                yield ev
                                _publish(ev)
                            elif block.get("type") == "thinking" and block.get("thinking"):
                                ev = ThinkingDelta(text=block["thinking"])
                                yield ev
                                _publish(ev)
            # Tool call chunks — only emit ToolUseStart from on_tool_start
            # (which has full input). tool_call_chunks creates duplicate entries
            # with empty input that the frontend can't match to results.
            # Thinking content (from additional_kwargs — Anthropic native)
            thinking = chunk.additional_kwargs.get("thinking", "")
            if thinking:
                ev = ThinkingDelta(text=thinking)
                yield ev
                _publish(ev)

        elif kind == "on_chat_model_end":
            response = event["data"]["output"]
            # Capture the final AIMessage for session saving
            if final_messages is not None:
                final_messages.append(response)
            # Finalize turn
            response_metadata = getattr(response, "response_metadata", {}) or {}
            stop_reason = response_metadata.get("stop_reason", "end_turn")
            usage = _extract_usage_from_response(response)
            final_output = _build_stream_final_output(final_messages or [response], usage)
            if final_output is not None:
                final_ev = FinalOutputReady(final_output=final_output)
                yield final_ev
                _publish(final_ev)
            ev = TurnComplete(stop_reason=stop_reason, usage=usage)
            yield ev
            _publish(ev)

            # Record TTFT/TBT metrics
            from cc.tracing.metrics import record_ttft, record_tbt, record_llm_tokens, record_turn_duration

            if _first_chunk_time and _turn_start_time:
                ttft = _first_chunk_time - _turn_start_time
                record_ttft(ttft)
            if _chunk_timestamps and len(_chunk_timestamps) > 1:
                intervals = [_chunk_timestamps[i+1] - _chunk_timestamps[i] for i in range(len(_chunk_timestamps)-1)]
                avg_tbt = sum(intervals) / len(intervals)
                record_tbt(avg_tbt)
            if _turn_start_time:
                record_turn_duration(time.perf_counter() - _turn_start_time)

            # Record token usage metrics
            record_llm_tokens(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )

            # Reset per-turn tracking
            _turn_start_time = None
            _first_chunk_time = None
            _chunk_timestamps = None

        elif kind == "on_tool_start":
            # CCToolNode calls tool.ainvoke() internally, triggering
            # on_tool_start per tool. This provides the full input dict
            # (vs tool_call_chunks which only has the name).
            # Only emit if we haven't already seen this tool via tool_call_chunks.
            tool_name = event["name"]
            tool_input = event["data"].get("input", {})

            # Record tool call metric
            from cc.tracing.metrics import record_tool_call
            record_tool_call(tool_name=tool_name)
            ev = ToolUseStart(
                tool_name=tool_name,
                tool_id="",
                input=tool_input,
            )
            yield ev
            _publish(ev)

        elif kind == "on_tool_end":
            # CCToolNode uses tool.ainvoke() internally, which triggers
            # on_tool_start/on_tool_end per tool. But the ToolMessage output
            # from CCToolNode is captured via on_chain_end (node="tools")
            # below, where we have proper tool_call_id mapping.
            # Skip on_tool_end to avoid duplicate/empty ToolResultReady events.
            pass

        elif kind == "on_chain_end":
            # CCToolNode is a custom chain node — its results come as on_chain_end,
            # not on_tool_end. Extract ToolMessages from the output.
            node_name = event.get("name", "")
            if node_name == "tools":
                output = event["data"].get("output", {})
                messages = output.get("messages", []) if isinstance(output, dict) else []
                for msg in messages:
                    if hasattr(msg, "content") and hasattr(msg, "tool_call_id"):
                        content = str(msg.content)[:500] if msg.content else ""
                        is_error = getattr(msg, "status", "") == "error"
                        ev = ToolResultReady(
                            tool_id="",
                            content=content,
                            is_error=is_error,
                        )
                        yield ev
                        _publish(ev)
                        if final_messages is not None:
                            final_messages.append(msg)
            elif node_name:
                logger.debug("on_chain_end node=%s", node_name)

        elif kind == "on_chain_error":
            error = event["data"].get("error", "Unknown error")
            ev = ErrorEvent(
                message=str(error),
                is_recoverable=False,
            )
            yield ev
            _publish(ev)


def _extract_usage_from_response(response: Any) -> Any:
    """Extract Usage from ChatAnthropic response metadata.

    Anthropic API: usage is in response_metadata["usage"] with
    input_tokens/output_tokens/cache_creation_input_tokens/cache_read_input_tokens.

    Fireworks/compatible APIs: usage is in the usage_metadata attribute with
    input_tokens/output_tokens/total_tokens/input_token_details.cache_creation/cache_read.
    """
    from cc.models.messages import Usage

    # Try Anthropic-style response_metadata["usage"] first
    response_metadata = getattr(response, "response_metadata", {}) or {}
    usage_meta = response_metadata.get("usage", {})

    if not usage_meta:
        # Try usage_metadata attribute (Fireworks/compatible APIs)
        usage_attr = getattr(response, "usage_metadata", None)
        if usage_attr and isinstance(usage_attr, dict):
            cache_details = usage_attr.get("input_token_details", {})
            usage_meta = {
                "input_tokens": usage_attr.get("input_tokens", 0),
                "output_tokens": usage_attr.get("output_tokens", 0),
                "cache_creation_input_tokens": cache_details.get("cache_creation", 0),
                "cache_read_input_tokens": cache_details.get("cache_read", 0),
            }

    return Usage(
        input_tokens=usage_meta.get("input_tokens", 0),
        output_tokens=usage_meta.get("output_tokens", 0),
        cache_creation_input_tokens=usage_meta.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=usage_meta.get("cache_read_input_tokens", 0),
    )


def _build_stream_final_output(messages: list[Any], usage: Any) -> Any | None:
    """Build and optionally attach FinalOutput to the active audit trace."""
    from cc.config import get_config

    cfg = get_config()
    if not cfg.structured_final_output_enabled:
        return None

    from cc.audit.recorder import get_audit_recorder
    from cc.output.builder import build_final_output

    recorder = get_audit_recorder()
    audit_trace = getattr(recorder, "trace", None)
    final_output = build_final_output(messages, audit_trace=audit_trace, usage=usage)
    if cfg.final_output_audit_enabled and audit_trace is not None:
        audit_trace.final_output = final_output
    return final_output


def _publish(query_event: QueryEvent) -> None:
    """Publish a QueryEvent to the global EventBus as a HarnessEvent.

    If the bus is NullBus (default), this is a no-op with zero overhead.
    If a real EventBus is active, the event is converted to HarnessEvent
    and dispatched to all matching subscribers.
    """
    bus = get_event_bus()
    if isinstance(bus, NullBus):
        return
    harness_event = from_query_event(query_event)
    bus.publish(harness_event)
