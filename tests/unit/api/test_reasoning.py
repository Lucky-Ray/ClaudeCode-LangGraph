"""Tests for reasoning delta normalization (Batch 15)."""

from __future__ import annotations

from types import SimpleNamespace

from cc.api.reasoning import (
    extract_content_delta,
    extract_reasoning_delta,
    iter_tool_call_deltas,
)


class TestExtractReasoning:
    def test_reasoning_content_dict(self) -> None:
        assert extract_reasoning_delta({"reasoning_content": "step 1"}) == "step 1"

    def test_reasoning_fallback_field(self) -> None:
        assert extract_reasoning_delta({"reasoning": "alt"}) == "alt"

    def test_reasoning_object_attr(self) -> None:
        delta = SimpleNamespace(reasoning_content="thinking...", content=None)
        assert extract_reasoning_delta(delta) == "thinking..."

    def test_no_reasoning_returns_none(self) -> None:
        assert extract_reasoning_delta({"content": "hi"}) is None

    def test_empty_string_is_none(self) -> None:
        assert extract_reasoning_delta({"reasoning_content": ""}) is None

    def test_none_delta(self) -> None:
        assert extract_reasoning_delta(None) is None


class TestExtractContent:
    def test_content_dict(self) -> None:
        assert extract_content_delta({"content": "hello"}) == "hello"

    def test_content_object(self) -> None:
        assert extract_content_delta(SimpleNamespace(content="hi")) == "hi"

    def test_empty_is_none(self) -> None:
        assert extract_content_delta({"content": ""}) is None


class TestIterToolCalls:
    def test_empty(self) -> None:
        assert iter_tool_call_deltas({"tool_calls": None}) == []

    def test_first_chunk_has_id_and_name(self) -> None:
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "read_file", "arguments": '{"path":'},
                }
            ]
        }
        out = iter_tool_call_deltas(delta)
        assert out == [
            {"index": 0, "id": "call_1", "name": "read_file", "arguments": '{"path":'}
        ]

    def test_object_shape(self) -> None:
        call = SimpleNamespace(
            index=1, id=None, function=SimpleNamespace(name=None, arguments='"x"}')
        )
        delta = SimpleNamespace(tool_calls=[call])
        out = iter_tool_call_deltas(delta)
        assert out == [{"index": 1, "id": None, "name": None, "arguments": '"x"}'}]

    def test_missing_index_falls_back_to_position(self) -> None:
        delta = {"tool_calls": [{"id": "c", "function": {"name": "f", "arguments": ""}}]}
        out = iter_tool_call_deltas(delta)
        assert out[0]["index"] == 0
