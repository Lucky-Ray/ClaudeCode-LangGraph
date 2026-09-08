"""CLI HITL persistence — give the CLI interrupt flow cross-restart recovery.

Background
----------
The CLI interrupt manager (:class:`cc.hitl.cli.CliInterruptManager`) blocks on
``console.input()`` and keeps the pending question only in the in-memory call
stack. If the process exits before the user answers (Ctrl+C / Ctrl+D / crash),
the interrupt point is lost — the half-finished turn cannot be resumed.

The Web flow already has :class:`cc.hitl.state_machine.HitlStateMachine`, but it
requires a SQLAlchemy async ``session_factory`` bound to the SQL session backend.
The CLI defaults to the JSONL backend and has no SQL engine, so it cannot reuse
that state machine directly.

This module closes that gap with a **self-contained, opt-in** store: it owns a
tiny aiosqlite engine under ``~/.claude/hitl/`` and reuses the exact same
``pending_feedback`` ORM row (:class:`cc.session.sql_schema.PendingFeedbackRow`)
and :class:`~cc.hitl.state_machine.HitlStateMachine` transitions as the Web flow.

Design constraints honoured
---------------------------
- **Non-invasive**: new file, new sqlite DB. Does not touch the JSONL session
  backend, existing REPL behaviour, or the Web flow.
- **Opt-in / degrade-safe**: if aiosqlite/SQLAlchemy is unavailable or the DB
  cannot be opened, every method degrades to a no-op — the CLI keeps its old
  in-memory-only behaviour, never crashes.
- **Minimal**: only what CLI recovery needs — save on ask, clear on answer,
  keep on abnormal exit, detect-and-resume on restart.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _default_db_path() -> Path:
    """Return the CLI HITL sqlite path: ~/.claude/hitl/pending.db."""
    from cc.session.paths import get_claude_dir

    hitl_dir = get_claude_dir() / "hitl"
    hitl_dir.mkdir(parents=True, exist_ok=True)
    return hitl_dir / "pending.db"


class CliHitlStore:
    """Self-contained sqlite-backed HITL persistence for the CLI.

    Wraps :class:`~cc.hitl.state_machine.HitlStateMachine` with a private
    aiosqlite engine so the CLI gets cross-restart pause/resume without needing
    the SQL session backend. All operations degrade to no-ops when unavailable.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path) if db_path else None
        self._machine: Any | None = None
        self._available = False
        self._initialized = False

    async def _ensure_initialized(self) -> None:
        """Lazily create the sqlite engine + pending_feedback table.

        Marks the store unavailable (no-op mode) on any failure.
        """
        if self._initialized:
            return
        self._initialized = True
        try:
            from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

            from cc.session.sql_schema import Base
            from cc.hitl.state_machine import HitlStateMachine

            db_path = self._db_path or _default_db_path()
            engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(engine, expire_on_commit=False)
            self._machine = HitlStateMachine(session_factory)
            self._available = True
        except Exception as exc:  # aiosqlite missing / disk error → no-op mode
            logger.debug("CliHitlStore unavailable, HITL recovery disabled: %s", exc)
            self._available = False

    async def save_pending(
        self,
        session_id: str,
        prompt: str,
        choices: list[str] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Persist a pending interrupt before blocking on user input."""
        await self._ensure_initialized()
        if not self._available or self._machine is None:
            return
        try:
            await self._machine.save_pending(
                session_id=session_id,
                prompt=prompt,
                choices=choices,
                context=context,
            )
        except Exception as exc:
            logger.debug("CliHitlStore.save_pending failed (non-critical): %s", exc)

    async def clear(self, session_id: str) -> None:
        """Remove a pending interrupt after it is answered normally."""
        await self._ensure_initialized()
        if not self._available or self._machine is None:
            return
        try:
            # resume() consumes+deletes the pending row and advances state.
            await self._machine.resume(session_id, response="__answered__")
        except Exception as exc:
            logger.debug("CliHitlStore.clear failed (non-critical): %s", exc)

    async def load_pending(self, session_id: str) -> Any | None:
        """Load a pending interrupt for a session (None if none/unavailable)."""
        await self._ensure_initialized()
        if not self._available or self._machine is None:
            return None
        try:
            return await self._machine.load_pending(session_id)
        except Exception as exc:
            logger.debug("CliHitlStore.load_pending failed (non-critical): %s", exc)
            return None

    async def list_pending(self) -> list[str]:
        """List session ids that have an unanswered pending interrupt."""
        await self._ensure_initialized()
        if not self._available or self._machine is None:
            return []
        try:
            return await self._machine.list_pending()
        except Exception as exc:
            logger.debug("CliHitlStore.list_pending failed (non-critical): %s", exc)
            return []
