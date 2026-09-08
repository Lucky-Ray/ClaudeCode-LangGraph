"""SourceOwnership — request-level event filtering by session identity.

Inspired by NooS _SourceOwnership pattern. In NooS, each RunContext
binds to a Crew/Flow instance tree and filters events by id() matching.
CC's version binds to session_id (string match, more portable) since
our events carry metadata.session_id.

Why this matters:
  In multi-session server mode, multiple concurrent sessions share the
  same event loop. An EventBus subscription that doesn't filter by
  ownership would receive events from ALL sessions — a data leak and
  a correctness bug. SourceOwnership ensures each subscriber only gets
  events from its own session.

Usage:
  ownership = SourceOwnership(session_id="abc-123")
  bus.subscribe("*", ownership.wrap(my_handler))
  # my_handler only receives events where metadata.session_id == "abc-123"
"""

from __future__ import annotations

from cc.events.standard import HarnessEvent


class SourceOwnership:
    """Filter events by session identity.

    Checks event.metadata.session_id against the bound session_id.
    Events without metadata or without session_id are always passed
    (they are global events like error/compact that belong to all sessions).
    """

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id

    @property
    def session_id(self) -> str:
        return self._session_id

    def owns(self, event: HarnessEvent) -> bool:
        """Check if event belongs to this session.

        Returns True if:
        - event.metadata is None or empty (global event)
        - event.metadata.session_id matches our session_id
        Returns False if session_id mismatch.
        """
        if not event.metadata:
            return True  # Global event — belongs to all sessions

        event_session = event.metadata.get("session_id")
        if event_session is None:
            return True  # No session tag — treat as global

        return event_session == self._session_id

    def wrap(self, handler):
        """Wrap an async handler to only receive owned events.

        Returns a new handler that:
        1. Checks owns(event)
        2. If True, calls the original handler
        3. If False, skips silently
        """
        async def _owned_handler(event: HarnessEvent):
            if self.owns(event):
                result = handler(event)
                if hasattr(result, "__await__"):
                    await result
                return result

        _owned_handler._ownership = self  # type: ignore[attr-defined]
        _owned_handler._inner = handler  # type: ignore[attr-defined]
        return _owned_handler

    def __repr__(self) -> str:
        return f"SourceOwnership(session_id={self._session_id!r})"