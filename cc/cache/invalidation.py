"""Invalidation coordinator — unified cache invalidation across subsystems.

Centralizes invalidation events so subsystems (hot_messages, prompt cache,
vector store) can register callbacks for events like /clear, session delete,
CLAUDE.md change, etc. Each subsystem only needs to register; the coordinator
calls all matching callbacks when an event occurs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class InvalidationCoordinator:
    """Singleton coordinator for cross-subsystem invalidation.

    Events:
    - "clear": /clear command → clear hot_messages, reset in-memory state
    - "delete_session": session deleted → clear hot_messages, remove vector entries
    - "cwd_change": project directory changed → clear prompt cache, update scope
    - "file_change": .md file deleted → remove metadata + vector entry

    Usage:
        coordinator = InvalidationCoordinator()
        coordinator.register("clear", hot_messages.clear)
        coordinator.register("delete_session", vector_backend.delete_session)

        coordinator.on_clear(session_id="abc")
        coordinator.on_delete_session(session_id="abc")
    """

    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[..., Any]]] = {}

    def register(self, event: str, callback: Callable[..., Any]) -> None:
        """Register a callback for an event type."""
        if event not in self._callbacks:
            self._callbacks[event] = []
        self._callbacks[event].append(callback)

    def unregister(self, event: str, callback: Callable[..., Any]) -> None:
        """Remove a previously registered callback."""
        if event in self._callbacks:
            self._callbacks[event] = [cb for cb in self._callbacks[event] if cb != callback]

    def _fire(self, event: str, **kwargs: Any) -> None:
        """Fire all registered callbacks for an event."""
        callbacks = self._callbacks.get(event, [])
        for cb in callbacks:
            try:
                cb(**kwargs)
            except Exception as exc:
                logger.debug("Invalidation callback %s failed for event %s: %s", cb.__name__, event, exc)

    def on_clear(self, session_id: str) -> None:
        """Fire callbacks for /clear event."""
        self._fire("clear", session_id=session_id)

    def on_delete_session(self, session_id: str) -> None:
        """Fire callbacks for session deletion."""
        self._fire("delete_session", session_id=session_id)

    def on_cwd_change(self, old_cwd: str, new_cwd: str) -> None:
        """Fire callbacks for project directory change."""
        self._fire("cwd_change", old_cwd=old_cwd, new_cwd=new_cwd)

    def on_file_change(self, file_path: str) -> None:
        """Fire callbacks for .md file deletion or modification."""
        self._fire("file_change", file_path=file_path)


# Global singleton
_global_coordinator: InvalidationCoordinator | None = None


def get_invalidation_coordinator() -> InvalidationCoordinator | None:
    """Get the global coordinator (or None if not initialized)."""
    return _global_coordinator


def set_invalidation_coordinator(coordinator: InvalidationCoordinator | None) -> None:
    """Set the global coordinator."""
    global _global_coordinator
    _global_coordinator = coordinator