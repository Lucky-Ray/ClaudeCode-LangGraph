"""Tests for session recording (SessionRecorder + SessionEventFactory)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from cc.core.events import (
    ErrorEvent,
    TextDelta,
    ThinkingDelta,
    ToolResultReady,
    ToolUseStart,
    TurnComplete,
)
from cc.models.messages import Usage
from cc.server.session_recording import (
    NullRecorder,
    SessionEvent,
    SessionEventFactory,
    SessionRecorder,
    create_session_recorder,
)


# ── SessionEvent ──────────────────────────────────────────────────────────────

class TestSessionEvent:
    def test_to_dict_minimal(self):
        e = SessionEvent(event_type="user_input", content="hello")
        d = e.to_dict()
        assert d["event_type"] == "user_input"
        assert d["content"] == "hello"
        assert "timestamp" in d

    def test_to_dict_with_metadata(self):
        e = SessionEvent(
            event_type="tool_call",
            content="Calling bash",
            metadata={"tool_name": "bash"},
        )
        d = e.to_dict()
        assert d["metadata"]["tool_name"] == "bash"

    def test_to_dict_omits_empty_metadata(self):
        e = SessionEvent(event_type="user_input", content="hi")
        d = e.to_dict()
        assert "metadata" not in d


# ── SessionEventFactory ───────────────────────────────────────────────────────

class TestSessionEventFactory:
    def test_from_user_input(self):
        e = SessionEventFactory.from_user_input("hello", session_id="s1")
        assert e.event_type == "user_input"
        assert e.content == "hello"
        assert e.metadata["session_id"] == "s1"

    def test_from_user_input_truncation(self):
        long_text = "x" * 20000
        e = SessionEventFactory.from_user_input(long_text)
        assert len(e.content) == 10000

    def test_from_assistant_response(self):
        e = SessionEventFactory.from_assistant_response(
            "result text",
            stop_reason="end_turn",
            session_id="s1",
            input_tokens=100,
            output_tokens=50,
        )
        assert e.event_type == "assistant_response"
        assert e.metadata["stop_reason"] == "end_turn"
        assert e.metadata["input_tokens"] == 100

    def test_from_assistant_response_with_tool_calls(self):
        e = SessionEventFactory.from_assistant_response(
            "text",
            tool_calls=[{"name": "bash", "args": {"cmd": "ls"}}],
        )
        assert len(e.metadata["tool_calls"]) == 1
        assert e.metadata["tool_calls"][0]["name"] == "bash"

    def test_from_tool_call(self):
        e = SessionEventFactory.from_tool_call("bash", {"cmd": "ls"}, session_id="s1")
        assert e.event_type == "tool_call"
        assert e.metadata["tool_name"] == "bash"

    def test_from_tool_result(self):
        e = SessionEventFactory.from_tool_result("bash", "output", is_error=False)
        assert e.event_type == "tool_result"
        assert e.content == "output"
        assert e.metadata["is_error"] is False

    def test_from_query_event_text_delta_off(self):
        e = SessionEventFactory.from_query_event(TextDelta(text="hi"), "off")
        assert e is None

    def test_from_query_event_text_delta_input_only(self):
        e = SessionEventFactory.from_query_event(TextDelta(text="hi"), "input_only")
        assert e is None

    def test_from_query_event_text_delta_input_output(self):
        e = SessionEventFactory.from_query_event(TextDelta(text="hi"), "input_output")
        assert e is not None
        assert e.event_type == "assistant_response"
        assert e.content == "hi"

    def test_from_query_event_tool_use_start(self):
        e = SessionEventFactory.from_query_event(
            ToolUseStart(tool_name="bash", tool_id="", input={"cmd": "ls"}),
            "input_output",
        )
        assert e is not None
        assert e.event_type == "tool_call"
        assert e.metadata["tool_name"] == "bash"

    def test_from_query_event_tool_result(self):
        e = SessionEventFactory.from_query_event(
            ToolResultReady(tool_id="", content="ok", is_error=False),
            "input_output",
        )
        assert e is not None
        assert e.event_type == "tool_result"

    def test_from_query_event_turn_complete(self):
        e = SessionEventFactory.from_query_event(
            TurnComplete(stop_reason="end_turn", usage=Usage(input_tokens=10, output_tokens=5)),
            "input_output",
        )
        assert e is not None
        assert e.metadata["input_tokens"] == 10

    def test_from_query_event_error(self):
        e = SessionEventFactory.from_query_event(
            ErrorEvent(message="fail", is_recoverable=True),
            "input_output",
        )
        assert e is not None
        assert e.content == "fail"


# ── SessionRecorder ───────────────────────────────────────────────────────────

class TestSessionRecorder:
    def test_off_mode(self):
        r = SessionRecorder(mode="off")
        assert not r.is_recording()
        r.record_user_input("hello", "s1")
        assert len(r.events) == 0

    def test_input_only_mode(self):
        r = SessionRecorder(mode="input_only")
        assert r.is_recording()
        r.record_user_input("hello", "s1")
        assert len(r.events) == 1
        assert r.events[0].event_type == "user_input"

    def test_input_only_skips_assistant(self):
        r = SessionRecorder(mode="input_only")
        r.record_assistant_response("response text", session_id="s1")
        assert len(r.events) == 0

    def test_input_output_mode(self):
        r = SessionRecorder(mode="input_output")
        r.record_user_input("hello", "s1")
        r.record_assistant_response("response", session_id="s1")
        r.record_tool_call("bash", {"cmd": "ls"}, session_id="s1")
        r.record_tool_result("bash", "output", session_id="s1")
        assert len(r.events) == 4

    def test_to_dicts(self):
        r = SessionRecorder(mode="input_only")
        r.record_user_input("hello", "s1")
        dicts = r.to_dicts()
        assert len(dicts) == 1
        assert dicts[0]["event_type"] == "user_input"

    def test_clear(self):
        r = SessionRecorder(mode="input_only")
        r.record_user_input("hello", "s1")
        r.clear()
        assert len(r.events) == 0

    def test_record_query_event(self):
        r = SessionRecorder(mode="input_output")
        r.record_query_event("s1", TextDelta(text="hello"))
        assert len(r.events) == 1
        assert r.events[0].content == "hello"


# ── SessionRecorder with JSONL persistence ─────────────────────────────────────

class TestSessionRecorderJsonl:
    def test_jsonl_file_created(self, tmp_path):
        r = SessionRecorder(mode="input_only", sessions_dir=tmp_path)
        r.record_user_input("hello", "s1")
        r.close_session("s1")

        jsonl_path = tmp_path / "s1.recording.jsonl"
        assert jsonl_path.exists()
        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["event_type"] == "user_input"
        assert data["content"] == "hello"

    def test_jsonl_append_multiple(self, tmp_path):
        r = SessionRecorder(mode="input_output", sessions_dir=tmp_path)
        r.record_user_input("hello", "s1")
        r.record_query_event("s1", TextDelta(text="response"))
        r.close_session("s1")

        jsonl_path = tmp_path / "s1.recording.jsonl"
        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_jsonl_multiple_sessions(self, tmp_path):
        r = SessionRecorder(mode="input_only", sessions_dir=tmp_path)
        r.record_user_input("hello s1", "s1")
        r.record_user_input("hello s2", "s2")
        r.close_all()

        assert (tmp_path / "s1.recording.jsonl").exists()
        assert (tmp_path / "s2.recording.jsonl").exists()

    def test_off_mode_no_file(self, tmp_path):
        r = SessionRecorder(mode="off", sessions_dir=tmp_path)
        r.record_user_input("hello", "s1")
        r.close_session("s1")
        assert not (tmp_path / "s1.recording.jsonl").exists()


# ── NullRecorder ──────────────────────────────────────────────────────────────

class TestNullRecorder:
    def test_mode_off(self):
        r = NullRecorder()
        assert r.mode == "off"
        assert not r.is_recording()

    def test_all_methods_noop(self):
        r = NullRecorder()
        r.record_user_input("hello", "s1")
        r.record_assistant_response("text")
        r.record_tool_call("bash")
        r.record_tool_result("bash", "out")
        r.record_query_event("s1", TextDelta(text="hi"))
        assert r.events == []
        assert r.to_dicts() == []


# ── create_session_recorder ────────────────────────────────────────────────────

class TestCreateSessionRecorder:
    def test_off_returns_null(self):
        r = create_session_recorder("off")
        assert isinstance(r, NullRecorder)

    def test_input_only_returns_recorder(self):
        r = create_session_recorder("input_only")
        assert isinstance(r, SessionRecorder)
        assert r.mode == "input_only"

    def test_input_output_returns_recorder(self):
        r = create_session_recorder("input_output")
        assert isinstance(r, SessionRecorder)
        assert r.mode == "input_output"
