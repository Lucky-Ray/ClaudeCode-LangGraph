"""Tests for QueryEvent → HarnessEvent mapper."""

from __future__ import annotations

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
from cc.models.messages import Usage
from cc.output.schema import FinalOutput
from cc.events.mapper import from_query_event, from_query_events
from cc.events.standard import EventKind


class TestFromQueryEvent:
    """Tests for individual event mapping."""

    def test_text_delta(self) -> None:
        event = TextDelta(text="hello")
        result = from_query_event(event)
        assert result.kind == EventKind.TEXT_DELTA
        assert result.payload["text"] == "hello"

    def test_thinking_delta(self) -> None:
        event = ThinkingDelta(text="pondering...")
        result = from_query_event(event)
        assert result.kind == EventKind.THINKING_DELTA
        assert result.payload["text"] == "pondering..."

    def test_tool_use_start(self) -> None:
        event = ToolUseStart(tool_name="bash", tool_id="t1", input={"command": "ls"})
        result = from_query_event(event)
        assert result.kind == EventKind.TOOL_START
        assert result.payload["tool_name"] == "bash"
        assert result.payload["tool_id"] == "t1"
        assert result.payload["input"] == {"command": "ls"}

    def test_tool_result_ready(self) -> None:
        event = ToolResultReady(tool_id="t1", content="file.txt", is_error=False)
        result = from_query_event(event)
        assert result.kind == EventKind.TOOL_RESULT
        assert result.payload["tool_id"] == "t1"
        assert result.payload["content"] == "file.txt"
        assert result.payload["is_error"] is False

    def test_tool_result_error(self) -> None:
        event = ToolResultReady(tool_id="t2", content="not found", is_error=True)
        result = from_query_event(event)
        assert result.payload["is_error"] is True

    def test_turn_complete(self) -> None:
        event = TurnComplete(
            stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=50),
        )
        result = from_query_event(event)
        assert result.kind == EventKind.TURN_COMPLETE
        assert result.payload["stop_reason"] == "end_turn"
        assert result.payload["input_tokens"] == 100
        assert result.payload["output_tokens"] == 50

    def test_final_output_ready(self) -> None:
        event = FinalOutputReady(final_output=FinalOutput(answer="done"))
        result = from_query_event(event)
        assert result.kind == EventKind.FINAL_OUTPUT
        assert result.payload["answer"] == "done"
        assert result.payload["schema_version"] == "final_output.v1"

    def test_compact_occurred(self) -> None:
        event = CompactOccurred(summary_preview="Summarized conversation...")
        result = from_query_event(event)
        assert result.kind == EventKind.COMPACT_OCCURRED
        assert "Summarized" in result.payload["summary_preview"]

    def test_error_event(self) -> None:
        event = ErrorEvent(message="API timeout", is_recoverable=True)
        result = from_query_event(event)
        assert result.kind == EventKind.ERROR
        assert result.payload["message"] == "API timeout"
        assert result.payload["is_recoverable"] is True

    def test_has_timestamp(self) -> None:
        event = TextDelta(text="x")
        result = from_query_event(event)
        assert result.timestamp > 0


class TestFromQueryEvents:
    """Tests for batch event mapping."""

    def test_batch_mapping(self) -> None:
        events = [
            TextDelta(text="a"),
            TextDelta(text="b"),
            TurnComplete(stop_reason="end_turn", usage=Usage(input_tokens=10, output_tokens=5)),
        ]
        results = from_query_events(events)
        assert len(results) == 3
        assert results[0].kind == EventKind.TEXT_DELTA
        assert results[2].kind == EventKind.TURN_COMPLETE

    def test_empty_list(self) -> None:
        assert from_query_events([]) == []
