"""In-memory session backend with capacity management.

Stores sessions in a process-local dict. No persistence across restarts.
Useful for unit tests, single-request scenarios, and development.

Supports LRU eviction and idle TTL (inspired by NS InMemorySessionService).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from datetime import UTC, datetime

from cc.session.base import SessionBackend, SessionData, SessionMeta


class InMemoryBackend:
    """Dict-based in-memory session storage with capacity management.

    Implements SessionBackend Protocol. Sessions live only in process memory.

    Args:
        max_sessions: Maximum number of sessions to keep. When exceeded, the
            least-recently-used session is evicted. None = unlimited.
        idle_ttl: Seconds of inactivity before a session expires. None = no expiry.
    """

    def __init__(
        self,
        max_sessions: int | None = None,
        idle_ttl: float | None = None,
    ) -> None:
        self._store: OrderedDict[str, SessionData] = OrderedDict()
        self._access_times: dict[str, float] = {}
        self._max_sessions = max_sessions
        self._idle_ttl = idle_ttl

    def _touch(self, session_id: str) -> None:
        """Update access time and move to end for LRU ordering."""
        self._access_times[session_id] = time.monotonic()
        if session_id in self._store:
            self._store.move_to_end(session_id)

    def _evict_expired(self) -> None:
        """Remove sessions that have exceeded idle TTL."""
        if self._idle_ttl is None:
            return
        cutoff = time.monotonic() - self._idle_ttl
        expired = [
            sid for sid, t in self._access_times.items() if t < cutoff
        ]
        for sid in expired:
            self._store.pop(sid, None)
            self._access_times.pop(sid, None)

    def _evict_lru(self) -> None:
        """Remove oldest sessions when max_sessions is exceeded."""
        if self._max_sessions is None:
            return
        while len(self._store) > self._max_sessions:
            oldest_id, _ = self._store.popitem(last=False)
            self._access_times.pop(oldest_id, None)

    async def load(self, session_id: str) -> SessionData | None:
        self._evict_expired()
        data = self._store.get(session_id)
        if data is not None:
            self._touch(session_id)
        return data

    async def save(self, session_id: str, data: SessionData) -> None:
        data.updated_at = datetime.now(UTC).isoformat()
        self._store[session_id] = data
        self._touch(session_id)
        self._evict_lru()

    async def delete(self, session_id: str) -> None:
        self._store.pop(session_id, None)
        self._access_times.pop(session_id, None)

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        self._evict_expired()
        metas = [
            SessionMeta(
                session_id=data.session_id,
                created_at=data.created_at,
                updated_at=data.updated_at,
                message_count=data.message_count,
                metadata=data.metadata,
            )
            for data in self._store.values()
        ]
        metas.sort(key=lambda m: m.updated_at, reverse=True)
        return metas[:limit]

    @property
    def session_count(self) -> int:
        """Current number of stored sessions."""
        return len(self._store)

    def clear(self) -> None:
        """Clear all sessions (test utility)."""
        self._store.clear()
        self._access_times.clear()
