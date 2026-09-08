"""Tests for WebSocket transport and A2A schema/transport.

Note: These tests are placed here because tests/unit/transport/ directory
needs to be created by the user. Once created, move this file there.
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock

# ========== A2A Schema Tests ==========


class TestA2ASchema:
    """Test A2A protocol dataclass serialization."""

    def test_part_to_dict_text(self) -> None:
        from cc.transport.a2a_schema import Part

        p = Part(type="text", text="hello")
        assert p.to_dict() == {"type": "text", "text": "hello"}

    def test_part_from_dict(self) -> None:
        from cc.transport.a2a_schema import Part

        p = Part.from_dict({"type": "text", "text": "world"})
        assert p.type == "text"
        assert p.text == "world"

    def test_message_text_property(self) -> None:
        from cc.transport.a2a_schema import Message, Part

        msg = Message(
            role="user",
            parts=[Part(type="text", text="hello "), Part(type="text", text="world")],
        )
        assert msg.text == "hello world"

    def test_message_to_dict(self) -> None:
        from cc.transport.a2a_schema import Message, Part

        msg = Message(role="agent", parts=[Part(type="text", text="hi")])
        d = msg.to_dict()
        assert d["role"] == "agent"
        assert len(d["parts"]) == 1
        assert d["parts"][0]["text"] == "hi"

    def test_task_request_from_dict(self) -> None:
        from cc.transport.a2a_schema import TaskRequest

        req = TaskRequest.from_dict({
            "id": "task-1",
            "message": {"role": "user", "parts": [{"type": "text", "text": "do something"}]},
        })
        assert req.id == "task-1"
        assert req.message.text == "do something"

    def test_task_response_to_dict(self) -> None:
        from cc.transport.a2a_schema import Message, Part, TaskResponse, TaskStatus

        resp = TaskResponse(
            id="task-1",
            status=TaskStatus.COMPLETED,
            message=Message(role="agent", parts=[Part(type="text", text="done")]),
        )
        d = resp.to_dict()
        assert d["id"] == "task-1"
        assert d["status"] == "completed"
        assert d["message"]["parts"][0]["text"] == "done"

    def test_task_status_update_to_dict(self) -> None:
        from cc.transport.a2a_schema import TaskStatus, TaskStatusUpdate

        update = TaskStatusUpdate(status=TaskStatus.WORKING)
        d = update.to_dict()
        assert d["status"] == "working"
        assert "timestamp" in d


# ========== A2A Transport Tests ==========


class TestA2ATransport:
    """Test HarnessEvent → A2A mapping."""

    def test_text_delta_maps_to_working(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.a2a import A2ATransport

        transport = A2ATransport(task_id="t1")
        event = HarnessEvent.text_delta("hello")
        update = transport.map_event(event)

        assert update is not None
        assert update.status.value == "working"
        assert update.message is not None
        assert update.message.parts[0].text == "hello"

    def test_turn_complete_maps_to_completed(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.a2a import A2ATransport

        transport = A2ATransport(task_id="t1")
        # First add some text
        transport.map_event(HarnessEvent.text_delta("response text"))
        # Then complete
        update = transport.map_event(HarnessEvent.turn_complete("end_turn"))

        assert update is not None
        assert update.status.value == "completed"
        assert update.message is not None
        assert "response text" in update.message.parts[0].text

    def test_error_maps_to_failed(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.a2a import A2ATransport

        transport = A2ATransport(task_id="t1")
        update = transport.map_event(HarnessEvent.error("something broke"))

        assert update is not None
        assert update.status.value == "failed"
        assert "something broke" in update.message.parts[0].text

    def test_tool_result_returns_none(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.a2a import A2ATransport

        transport = A2ATransport(task_id="t1")
        event = HarnessEvent.tool_result("tool-1", "file content")
        update = transport.map_event(event)
        assert update is None

    def test_get_final_response(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.a2a import A2ATransport

        transport = A2ATransport(task_id="t1")
        transport.map_event(HarnessEvent.text_delta("part1"))
        transport.map_event(HarnessEvent.text_delta("part2"))
        transport.map_event(HarnessEvent.turn_complete("end_turn"))

        resp = transport.get_final_response()
        assert resp["id"] == "t1"
        assert resp["status"] == "completed"
        assert resp["message"]["parts"][0]["text"] == "part1part2"

    def test_to_sse_line_format(self) -> None:
        from cc.transport.a2a import A2ATransport
        from cc.transport.a2a_schema import TaskStatus, TaskStatusUpdate

        transport = A2ATransport(task_id="t1")
        update = TaskStatusUpdate(status=TaskStatus.WORKING)
        line = transport.to_sse_line(update)

        assert line.startswith("data: ")
        assert line.endswith("\n\n")
        parsed = json.loads(line[6:].strip())
        assert parsed["status"] == "working"


# ========== WebSocket Transport Tests ==========


class TestWebSocketTransport:
    """Test WebSocket transport event sending and receiving."""

    async def test_send_event_serializes_harness_event(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.websocket import WebSocketTransport

        ws_mock = AsyncMock()
        transport = WebSocketTransport(ws_mock, session_id="s1")

        event = HarnessEvent.text_delta("hi")
        await transport.send_event(event)

        ws_mock.send_text.assert_called_once()
        sent = json.loads(ws_mock.send_text.call_args[0][0])
        assert sent["kind"] == "text_delta"
        assert sent["payload"]["text"] == "hi"

    async def test_receive_input_parses_json(self) -> None:
        from cc.transport.websocket import WebSocketTransport

        ws_mock = AsyncMock()
        ws_mock.receive_text.return_value = json.dumps({"type": "prompt", "message": "hello"})
        transport = WebSocketTransport(ws_mock, session_id="s1")

        result = await transport.receive_input()
        assert result == {"type": "prompt", "message": "hello"}

    async def test_receive_input_handles_plain_text(self) -> None:
        from cc.transport.websocket import WebSocketTransport

        ws_mock = AsyncMock()
        ws_mock.receive_text.return_value = "just plain text"
        transport = WebSocketTransport(ws_mock, session_id="s1")

        result = await transport.receive_input()
        assert result == {"type": "prompt", "message": "just plain text"}

    async def test_close_sets_closed_flag(self) -> None:
        from cc.events import HarnessEvent
        from cc.transport.websocket import WebSocketTransport

        ws_mock = AsyncMock()
        transport = WebSocketTransport(ws_mock, session_id="s1")

        await transport.close()

        # After close, send_event should be a no-op
        ws_mock.send_text.reset_mock()
        await transport.send_event(HarnessEvent.text_delta("x"))
        ws_mock.send_text.assert_not_called()

    def test_session_id_property(self) -> None:
        from cc.transport.websocket import WebSocketTransport

        ws_mock = AsyncMock()
        transport = WebSocketTransport(ws_mock, session_id="test-123")
        assert transport.session_id == "test-123"
