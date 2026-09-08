"""Shared filesystem path helpers for session-related persistence."""

from __future__ import annotations

from pathlib import Path


def get_claude_dir(claude_dir: Path | None = None) -> Path:
    """Return the root Claude data directory."""
    return claude_dir or (Path.home() / ".claude")


def get_sessions_dir(claude_dir: Path | None = None) -> Path:
    """Return the global transcript sessions directory."""
    return get_claude_dir(claude_dir) / "sessions"


def get_project_sessions_dir(cwd: str, claude_dir: Path | None = None) -> Path:
    """Return project-scoped sessions directory: ~/.claude/projects/{hash}/sessions/.

    Uses the same _project_id hash as the memory system for consistency.
    """
    from cc.memory.session_memory import _project_id

    return get_claude_dir(claude_dir) / "projects" / _project_id(cwd) / "sessions"


def get_checkpoints_dir(claude_dir: Path | None = None) -> Path:
    """Return the LangGraph checkpoint directory."""
    return get_claude_dir(claude_dir) / "checkpoints"
