"""Tests for structured final output stream events."""

from __future__ import annotations


class _Chunk:
    content = "hello"
    additional_kwargs: dict[str, str] = {}


class AIMessage:
    content = "final answer"
    response_metadata = {
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 5},
    }


class _Graph:
    async def astream_events(self, input_data, config, version):  # noqa: ANN001
        yield {"event": "on_chat_model_stream", "data": {"chunk": _Chunk()}}
        yield {"event": "on_chat_model_end", "data": {"output": AIMessage()}}


async def _collect_events():
    from cc.langgraph.stream_bridge import stream_graph_events

    events = []
    async for event in stream_graph_events(_Graph(), {}, {}, final_messages=[]):
        events.append(event)
    return events


def test_stream_emits_final_output_before_turn_complete(monkeypatch) -> None:
    import asyncio

    from cc.audit.recorder import NullAuditRecorder, set_audit_recorder
    from cc.config import reset_config
    from cc.core.events import FinalOutputReady, TurnComplete

    monkeypatch.setenv("CC_STRUCTURED_FINAL_OUTPUT", "1")
    reset_config()
    set_audit_recorder(NullAuditRecorder())

    events = asyncio.run(_collect_events())
    kinds = [type(event) for event in events]

    assert FinalOutputReady in kinds
    assert TurnComplete in kinds
    assert kinds.index(FinalOutputReady) < kinds.index(TurnComplete)
    final_event = next(event for event in events if isinstance(event, FinalOutputReady))
    assert final_event.final_output.answer == "final answer"
    assert final_event.final_output.summary.input_tokens == 3
    assert final_event.final_output.summary.output_tokens == 5
