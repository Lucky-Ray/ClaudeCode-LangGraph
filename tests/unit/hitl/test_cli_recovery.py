"""Tests for CLI HITL cross-restart recovery (CliHitlStore + CliInterruptManager)."""

from __future__ import annotations

import pytest

from cc.hitl.cli import CliInterruptManager
from cc.hitl.cli_store import CliHitlStore
from cc.hitl.contract import InterruptRequest


@pytest.fixture
def store(tmp_path):
    return CliHitlStore(db_path=tmp_path / "pending.db")


async def test_normal_answer_clears_pending(store):
    """Answering normally must leave no pending row behind."""
    mgr = CliInterruptManager(
        input_fn=lambda q: "yes",
        store=store,
        session_id="sess-1",
    )
    resp = await mgr.request_input(InterruptRequest(question="Approve?", choices=["yes", "no"]))
    assert resp.value == "yes"
    assert await store.load_pending("sess-1") is None
    assert await store.list_pending() == []


async def test_abnormal_exit_keeps_pending(store):
    """If the user aborts (KeyboardInterrupt), the pending row must survive."""

    def _abort(_q: str) -> str:
        raise KeyboardInterrupt

    mgr = CliInterruptManager(input_fn=_abort, store=store, session_id="sess-2")

    with pytest.raises(KeyboardInterrupt):
        await mgr.request_input(InterruptRequest(question="Approve file write?"))

    # Pending must be recoverable after the (simulated) crash.
    pending = await store.load_pending("sess-2")
    assert pending is not None
    assert pending.prompt == "Approve file write?"
    assert "sess-2" in await store.list_pending()


async def test_resume_after_restart(store, tmp_path):
    """A fresh store (new process) sees the persisted pending and can clear it."""

    def _abort(_q: str) -> str:
        raise EOFError

    mgr = CliInterruptManager(input_fn=_abort, store=store, session_id="sess-3")
    with pytest.raises(EOFError):
        await mgr.request_input(InterruptRequest(question="Continue?"))

    # Simulate a restart: brand new store pointing at the same DB file.
    store2 = CliHitlStore(db_path=tmp_path / "pending.db")
    pending = await store2.load_pending("sess-3")
    assert pending is not None
    assert pending.prompt == "Continue?"

    # Answering on resume clears it.
    await store2.clear("sess-3")
    assert await store2.load_pending("sess-3") is None


async def test_no_store_is_backward_compatible():
    """Without a store, the manager behaves exactly like the original (no persistence)."""
    mgr = CliInterruptManager(input_fn=lambda q: "hi")
    resp = await mgr.request_input(InterruptRequest(question="Name?"))
    assert resp.value == "hi"


async def test_unavailable_store_degrades_to_noop(tmp_path, monkeypatch):
    """If the sqlite engine cannot init, the store is a silent no-op (never crashes)."""
    store = CliHitlStore(db_path=tmp_path / "x.db")

    # Force initialization to fail.
    async def _boom() -> None:
        store._initialized = True
        store._available = False

    monkeypatch.setattr(store, "_ensure_initialized", _boom)

    # All ops must be safe no-ops.
    await store.save_pending("s", "q")
    assert await store.load_pending("s") is None
    assert await store.list_pending() == []
