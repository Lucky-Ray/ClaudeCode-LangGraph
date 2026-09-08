"""Tests for SQL session backend and HITL state machine.

Uses aiosqlite in-memory database (no external service needed).
Covers: save/load/delete/list往返, HITL state transitions,
pending_feedback save/resume/list cycle.
"""

from __future__ import annotations

import pytest

from cc.session.sql_backend import SqlBackend
from cc.session.base import SessionData
from cc.models.messages import UserMessage, AssistantMessage, CompactBoundaryMessage
from cc.hitl.state_machine import HitlStateMachine, HitlState


# In-memory SQLite URL for testing (no file on disk)
_TEST_URL = "sqlite+aiosqlite:///:memory:"


def _make_session(messages: list[str], session_id: str = "test") -> SessionData:
    """Create a SessionData with simple text messages."""
    return SessionData(
        session_id=session_id,
        messages=[UserMessage(content=m) for m in messages],
        metadata={},
        created_at="2026-06-02T00:00:00",
        updated_at="2026-06-02T00:00:00",
    )


class TestSqlBackend:
    @pytest.mark.asyncio
    async def test_save_and_load_roundtrip(self):
        backend = SqlBackend(url=_TEST_URL)
        data = _make_session(["hello", "world"], session_id="s1")
        await backend.save("s1", data)

        loaded = await backend.load("s1")
        assert loaded is not None
        assert loaded.session_id == "s1"
        assert len(loaded.messages) == 2
        assert loaded.messages[0].content == "hello"
        assert loaded.messages[1].content == "world"

        await backend.close()

    @pytest.mark.asyncio
    async def test_load_nonexistent_returns_none(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()
        result = await backend.load("nonexistent")
        assert result is None
        await backend.close()

    @pytest.mark.asyncio
    async def test_delete_session(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()
        data = _make_session(["msg"], session_id="s2")
        await backend.save("s2", data)

        await backend.delete("s2")
        result = await backend.load("s2")
        assert result is None
        await backend.close()

    @pytest.mark.asyncio
    async def test_list_sessions_ordered_by_update(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend.save("s3", _make_session(["a"], session_id="s3"))
        await backend.save("s4", _make_session(["b"], session_id="s4"))

        sessions = await backend.list_sessions(limit=10)
        assert len(sessions) >= 2
        session_ids = [s.session_id for s in sessions]
        assert "s3" in session_ids
        assert "s4" in session_ids
        await backend.close()

    @pytest.mark.asyncio
    async def test_save_updates_existing_session(self):
        backend = SqlBackend(url=_TEST_URL)
        data1 = _make_session(["first"], session_id="s5")
        await backend.save("s5", data1)

        data2 = _make_session(["first", "second"], session_id="s5")
        await backend.save("s5", data2)

        loaded = await backend.load("s5")
        assert len(loaded.messages) == 2
        assert loaded.messages[1].content == "second"
        await backend.close()

    @pytest.mark.asyncio
    async def test_mixed_message_types(self):
        backend = SqlBackend(url=_TEST_URL)
        data = SessionData(
            session_id="s6",
            messages=[
                UserMessage(content="question"),
                AssistantMessage(content="answer"),
                CompactBoundaryMessage(summary="summary"),
            ],
        )
        await backend.save("s6", data)

        loaded = await backend.load("s6")
        assert len(loaded.messages) == 3
        assert isinstance(loaded.messages[0], UserMessage)
        assert isinstance(loaded.messages[1], AssistantMessage)
        assert isinstance(loaded.messages[2], CompactBoundaryMessage)
        assert loaded.messages[2].summary == "summary"
        await backend.close()


class TestHitlStateMachine:
    @pytest.mark.asyncio
    async def test_save_and_load_pending(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()

        machine = HitlStateMachine(backend._session_factory)

        # First create a session so the state update can find it
        await backend.save("s1", _make_session(["msg"], session_id="s1"))

        await machine.save_pending(
            "s1", prompt="Approve file write?",
            interrupt_id="hitl-001",
            choices=["yes", "no"],
            context={"file": "test.py"},
        )

        pending = await machine.load_pending("s1")
        assert pending is not None
        assert pending.prompt == "Approve file write?"
        assert pending.choices == ["yes", "no"]
        assert pending.context == {"file": "test.py"}
        assert pending.interrupt_id == "hitl-001"

        await backend.close()

    @pytest.mark.asyncio
    async def test_load_pending_nonexistent(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()
        machine = HitlStateMachine(backend._session_factory)

        result = await machine.load_pending("nonexistent")
        assert result is None
        await backend.close()

    @pytest.mark.asyncio
    async def test_resume_deletes_pending(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()

        machine = HitlStateMachine(backend._session_factory)

        await backend.save("s2", _make_session(["msg"], session_id="s2"))
        await machine.save_pending("s2", prompt="Continue?")

        result = await machine.resume("s2", response="yes")
        assert result is not None
        assert result.prompt == "Continue?"

        # After resume, pending should be gone
        pending = await machine.load_pending("s2")
        assert pending is None

        await backend.close()

    @pytest.mark.asyncio
    async def test_list_pending_sessions(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()

        machine = HitlStateMachine(backend._session_factory)

        await backend.save("s3", _make_session(["msg"], session_id="s3"))
        await backend.save("s4", _make_session(["msg"], session_id="s4"))
        await machine.save_pending("s3", prompt="Check A?")
        await machine.save_pending("s4", prompt="Check B?")

        pending_list = await machine.list_pending()
        assert "s3" in pending_list
        assert "s4" in pending_list

        await backend.close()

    @pytest.mark.asyncio
    async def test_state_transitions(self):
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()

        machine = HitlStateMachine(backend._session_factory)

        await backend.save("s5", _make_session(["msg"], session_id="s5"))

        # Initial state: active
        data = await backend.load("s5")
        assert data.metadata.get("state") == "active"

        # Save pending → state = pending_input
        await machine.save_pending("s5", prompt="Approve?")
        data = await backend.load("s5")
        assert data.metadata.get("state") == HitlState.PENDING_INPUT.value

        # Resume → state = processing
        await machine.resume("s5", response="yes")
        data = await backend.load("s5")
        assert data.metadata.get("state") == HitlState.PROCESSING.value

        # Complete → state = completed
        await machine.complete("s5")
        data = await backend.load("s5")
        assert data.metadata.get("state") == HitlState.COMPLETED.value

        await backend.close()

    @pytest.mark.asyncio
    async def test_replace_semantics_overwrite_previous(self):
        """Only one pending per session — second save replaces first."""
        backend = SqlBackend(url=_TEST_URL)
        await backend._ensure_tables()

        machine = HitlStateMachine(backend._session_factory)

        await backend.save("s6", _make_session(["msg"], session_id="s6"))
        await machine.save_pending("s6", prompt="First question?")
        await machine.save_pending("s6", prompt="Second question?")

        pending = await machine.load_pending("s6")
        assert pending is not None
        assert pending.prompt == "Second question?"  # First was overwritten

        await backend.close()