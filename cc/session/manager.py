"""Unified session manager — the single bridge between the CLI and backends.

The CLI historically called :func:`cc.session.storage.save_session` /
``load_session`` directly, which hard-wired the JSONL file backend and bypassed
the :class:`~cc.session.factory.create_backend` factory. As a result Redis
backends, compaction strategies and ``compaction_check_interval`` had no effect
in the interactive REPL (only the web server used the factory).

``SessionManager`` wraps whatever :class:`~cc.session.base.SessionBackend` the
configuration selects and exposes a small message-centric API the REPL can use.
Because the REPL loops are ``async``, the manager simply ``await``\\s the
backend's async methods — no sync bridge is required.

Default behaviour is unchanged: with ``session_backend="jsonl"`` and compaction
disabled the manager writes the exact same ``.jsonl`` files as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Awaitable, Callable

from cc.models.messages import Message
from cc.session.base import SessionBackend, SessionData, SessionMeta
from cc.session.factory import SessionConfig, create_backend

if TYPE_CHECKING:
    from cc.config import CCConfig


class SessionManager:
    """Message-centric facade over a :class:`SessionBackend`.

    Construct via :meth:`from_config` (preferred) so the backend honours the
    full ``CCConfig`` (backend type, redis url, compaction settings), or pass an
    already-built backend for tests.
    """

    def __init__(self, backend: SessionBackend) -> None:
        self._backend = backend

    @property
    def backend(self) -> SessionBackend:
        return self._backend

    @classmethod
    def from_config(
        cls,
        cfg: CCConfig,
        summarize_fn: Callable[[list[Any]], Awaitable[str]] | None = None,
    ) -> SessionManager:
        """Build a manager whose backend matches ``cfg``.

        ``summarize_fn`` is forwarded to summary-based compaction strategies; it
        may be ``None`` when summarisation is not configured.
        """
        session_config = SessionConfig.from_cc_config(cfg, summarize_fn=summarize_fn)
        return cls(create_backend(session_config))

    async def load(self, session_id: str) -> list[Message] | None:
        """Return the messages for ``session_id`` or ``None`` if absent."""
        data = await self._backend.load(session_id)
        return None if data is None else data.messages

    async def save(self, session_id: str, messages: list[Message]) -> None:
        """Persist ``messages`` under ``session_id`` (create or overwrite)."""
        await self._backend.save(
            session_id, SessionData(session_id=session_id, messages=messages)
        )

    async def list(self, limit: int = 20) -> list[SessionMeta]:
        """List sessions ordered by recency, up to ``limit``."""
        return await self._backend.list_sessions(limit=limit)

    async def delete(self, session_id: str) -> None:
        """Delete a session. No-op if it does not exist."""
        await self._backend.delete(session_id)
