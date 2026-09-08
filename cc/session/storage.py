"""Backward-compatible session storage wrappers.

This module keeps the original public API (`save_session`, `load_session`,
`list_sessions`) while delegating the actual persistence work to the new
SessionBackend-based JSONL implementation.

When `cwd` is provided and `scope_strategy != "global"`, sessions are
stored under a project-scoped directory instead of the global one.
"""

from __future__ import annotations

from pathlib import Path

from cc.models.messages import Message
from cc.session.base import SessionData
from cc.session.jsonl_backend import JsonlBackend
from cc.session.paths import get_sessions_dir as _get_sessions_dir


def get_sessions_dir(claude_dir: Path | None = None) -> Path:
    """Return the sessions directory path. Does NOT create it."""
    return _get_sessions_dir(claude_dir)


def _build_backend(claude_dir: Path | None = None, cwd: str | None = None, scope_strategy: str = "cwd_only") -> JsonlBackend:
    return JsonlBackend(
        sessions_dir=get_sessions_dir(claude_dir) if not cwd or scope_strategy == "global" else None,
        cwd=cwd,
        scope_strategy=scope_strategy,
    )


def save_session(session_id: str, messages: list[Message], claude_dir: Path | None = None, cwd: str | None = None, scope_strategy: str = "cwd_only") -> Path:
    """Save a conversation session to JSONL."""
    backend = _build_backend(claude_dir, cwd=cwd, scope_strategy=scope_strategy)
    backend.save_sync(session_id, SessionData(session_id=session_id, messages=messages))
    return backend._sessions_dir / f"{session_id}.jsonl"


def load_session(session_id: str, claude_dir: Path | None = None, cwd: str | None = None, scope_strategy: str = "cwd_only") -> list[Message] | None:
    """Load a conversation session from JSONL."""
    backend = _build_backend(claude_dir, cwd=cwd, scope_strategy=scope_strategy)
    data = backend.load_sync(session_id)
    return None if data is None else data.messages


def list_sessions(claude_dir: Path | None = None, cwd: str | None = None, scope_strategy: str = "cwd_only") -> list[str]:
    """List available session IDs sorted by recency."""
    backend = _build_backend(claude_dir, cwd=cwd, scope_strategy=scope_strategy)
    return [meta.session_id for meta in backend.list_sessions_sync()]
