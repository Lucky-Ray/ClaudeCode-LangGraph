"""Tests for session backends (JsonlBackend, InMemoryBackend).

Verifies the new session abstraction layer works correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cc.models.messages import AssistantMessage, Message, UserMessage
from cc.models.content_blocks import TextBlock
from cc.session.base import SessionData
from cc.session.memory_backend import InMemoryBackend
from cc.session.jsonl_backend import JsonlBackend


class TestInMemoryBackend:
    """Tests for InMemoryBackend (async API)."""

    @pytest.mark.asyncio
    async def test_save_and_load(self) -> None:
        backend = InMemoryBackend()
        messages: list[Message] = [
            UserMessage(content="hello"),
            AssistantMessage(content=[TextBlock(text="hi")]),
        ]
        data = SessionData(session_id="s1", messages=messages)
        await backend.save("s1", data)
        loaded = await backend.load("s1")
        assert loaded is not None
        assert len(loaded.messages) == 2
        assert isinstance(loaded.messages[0], UserMessage)
        assert isinstance(loaded.messages[1], AssistantMessage)

    @pytest.mark.asyncio
    async def test_load_missing_returns_none(self) -> None:
        backend = InMemoryBackend()
        assert await backend.load("nonexistent") is None

    @pytest.mark.asyncio
    async def test_list_sessions(self) -> None:
        backend = InMemoryBackend()
        await backend.save("a", SessionData(session_id="a", messages=[UserMessage(content="x")]))
        await backend.save("b", SessionData(session_id="b", messages=[UserMessage(content="y")]))
        sessions = await backend.list_sessions()
        ids = {s.session_id for s in sessions}
        assert ids == {"a", "b"}

    @pytest.mark.asyncio
    async def test_delete(self) -> None:
        backend = InMemoryBackend()
        await backend.save("s1", SessionData(session_id="s1", messages=[UserMessage(content="x")]))
        await backend.delete("s1")
        assert await backend.load("s1") is None

    @pytest.mark.asyncio
    async def test_overwrite(self) -> None:
        backend = InMemoryBackend()
        await backend.save("s1", SessionData(session_id="s1", messages=[UserMessage(content="v1")]))
        await backend.save("s1", SessionData(session_id="s1", messages=[UserMessage(content="v2")]))
        loaded = await backend.load("s1")
        assert loaded is not None
        assert len(loaded.messages) == 1
        assert loaded.messages[0].content == "v2"  # type: ignore[union-attr]


class TestJsonlBackend:
    """Tests for JsonlBackend with real filesystem."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        backend = JsonlBackend(sessions_dir=tmp_path / "sessions")
        messages: list[Message] = [
            UserMessage(content="hello"),
            AssistantMessage(content=[TextBlock(text="world")]),
        ]
        data = SessionData(session_id="test-session", messages=messages)
        backend.save_sync("test-session", data)
        loaded = backend.load_sync("test-session")
        assert loaded is not None
        assert len(loaded.messages) == 2
        assert isinstance(loaded.messages[0], UserMessage)
        assert loaded.messages[0].content == "hello"

    def test_load_missing_returns_none(self, tmp_path: Path) -> None:
        backend = JsonlBackend(sessions_dir=tmp_path / "sessions")
        assert backend.load_sync("does-not-exist") is None

    def test_list_sessions(self, tmp_path: Path) -> None:
        backend = JsonlBackend(sessions_dir=tmp_path / "sessions")
        backend.save_sync("alpha", SessionData(session_id="alpha", messages=[UserMessage(content="a")]))
        backend.save_sync("beta", SessionData(session_id="beta", messages=[UserMessage(content="b")]))
        sessions = backend.list_sessions_sync()
        ids = {s.session_id for s in sessions}
        assert "alpha" in ids
        assert "beta" in ids

    def test_creates_directory(self, tmp_path: Path) -> None:
        sessions_dir = tmp_path / "nested" / "sessions"
        backend = JsonlBackend(sessions_dir=sessions_dir)
        backend.save_sync("s1", SessionData(session_id="s1", messages=[UserMessage(content="hi")]))
        assert sessions_dir.exists()

    @pytest.mark.asyncio
    async def test_async_save_load(self, tmp_path: Path) -> None:
        backend = JsonlBackend(sessions_dir=tmp_path / "sessions")
        data = SessionData(session_id="async-session", messages=[UserMessage(content="async test")])
        await backend.save("async-session", data)
        loaded = await backend.load("async-session")
        assert loaded is not None
        assert loaded.messages[0].content == "async test"

