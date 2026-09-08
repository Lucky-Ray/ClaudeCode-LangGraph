"""Tests for the OpenAI-compatible streaming adapter (Batch 15).

Uses a hand-rolled fake async client — no ``openai`` SDK or network required.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cc.api.openai_compat import (
    stream_response_openai,
    to_openai_messages,
    to_openai_tools,
)
from cc.core.events import TextDelta, ThinkingDelta, ToolUseStart, TurnComplete


# --------------------------------------------------------------------------- #
# Conversion helpers
# --------------------------------------------------------------------------- #
class TestToOpenAIMessages:
    def test_system_becomes_first_message(self) -> None:
        out = to_openai_messages([{"role": "user", "content": "hi"}], "be helpful")
        assert out[0] == {"role": "system", "content": "be helpful"}
        assert out[1] == {"role": "user", "content": "hi"}

    def test_assistant_tool_use_becomes_tool_calls(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "let me check"},
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {"p": "x"}},
                ],
            }
        ]
        out = to_openai_messages(messages, "")
        msg = out[0]
        assert msg["role"] == "assistant"
        assert msg["content"] == "let me check"
        assert msg["tool_calls"][0]["id"] == "t1"
        assert msg["tool_calls"][0]["function"]["name"] == "read"
        assert msg["tool_calls"][0]["function"]["arguments"] == '{"p": "x"}'

    def test_tool_result_becomes_tool_message(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "file body"},
                ],
            }
        ]
        out = to_openai_messages(messages, "")
        assert out[0] == {"role": "tool", "tool_call_id": "t1", "content": "file body"}

    def test_assistant_text_only_no_tool_calls_key(self) -> None:
        out = to_openai_messages(
            [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}], ""
        )
        assert "tool_calls" not in out[0]
        assert out[0]["content"] == "ok"


class TestToOpenAITools:
    def test_none_returns_none(self) -> None:
        assert to_openai_tools(None) is None

    def test_maps_schema(self) -> None:
        tools = [{"name": "read", "description": "d", "input_schema": {"type": "object"}}]
        out = to_openai_tools(tools)
        assert out == [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "d",
                    "parameters": {"type": "object"},
                },
            }
        ]


# --------------------------------------------------------------------------- #
# Fake streaming client
# --------------------------------------------------------------------------- #
def _chunk(
    *,
    reasoning: str | None = None,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(
        reasoning_content=reasoning, content=content, tool_calls=tool_calls
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks

    def __aiter__(self) -> _FakeStream:
        self._it = iter(self._chunks)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class _FakeCompletions:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks
        self.last_params: dict[str, Any] | None = None

    async def create(self, **params: Any) -> _FakeStream:
        self.last_params = params
        return _FakeStream(self._chunks)


class _FakeClient:
    def __init__(self, chunks: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(chunks))


async def _collect(client: Any, **kw: Any) -> list[Any]:
    events = []
    async for ev in stream_response_openai(
        client, messages=[{"role": "user", "content": "hi"}], system="sys", **kw
    ):
        events.append(ev)
    return events


# --------------------------------------------------------------------------- #
# Streaming behaviour
# --------------------------------------------------------------------------- #
class TestStreamResponseOpenAI:
    async def test_reasoning_then_text(self) -> None:
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        client = _FakeClient(
            [
                _chunk(reasoning="let me think"),
                _chunk(content="the answer"),
                _chunk(finish_reason="stop", usage=usage),
            ]
        )
        events = await _collect(client)

        assert any(isinstance(e, ThinkingDelta) and e.text == "let me think" for e in events)
        assert any(isinstance(e, TextDelta) and e.text == "the answer" for e in events)
        last = events[-1]
        assert isinstance(last, TurnComplete)
        assert last.stop_reason == "end_turn"
        assert last.usage.input_tokens == 10
        assert last.usage.output_tokens == 5

    async def test_tool_call_accumulation(self) -> None:
        client = _FakeClient(
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_1",
                            function=SimpleNamespace(name="read", arguments='{"path"'),
                        )
                    ]
                ),
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id=None,
                            function=SimpleNamespace(name=None, arguments=':"a.py"}'),
                        )
                    ]
                ),
                _chunk(finish_reason="tool_calls"),
            ]
        )
        events = await _collect(client)

        starts = [e for e in events if isinstance(e, ToolUseStart)]
        assert len(starts) == 1
        assert starts[0].tool_name == "read"
        assert starts[0].tool_id == "call_1"
        assert starts[0].input == {"path": "a.py"}

        last = events[-1]
        assert isinstance(last, TurnComplete)
        assert last.stop_reason == "tool_use"

    async def test_error_yields_error_event_when_not_raising(self) -> None:
        class _BoomCompletions:
            async def create(self, **params: Any) -> Any:
                raise RuntimeError("boom")

        client = SimpleNamespace(chat=SimpleNamespace(completions=_BoomCompletions()))
        from cc.core.events import ErrorEvent

        events = await _collect(client)
        assert len(events) == 1
        assert isinstance(events[0], ErrorEvent)
        assert "boom" in events[0].message

    async def test_error_reraises_when_requested(self) -> None:
        class _BoomCompletions:
            async def create(self, **params: Any) -> Any:
                raise RuntimeError("boom")

        client = SimpleNamespace(chat=SimpleNamespace(completions=_BoomCompletions()))
        with pytest.raises(RuntimeError):
            await _collect(client, raise_on_error=True)
