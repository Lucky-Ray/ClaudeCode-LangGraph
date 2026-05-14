"""Custom LangGraph checkpointer using JSONL format for session persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

logger = logging.getLogger(__name__)


class JsonlSaver(BaseCheckpointSaver):
    """Custom checkpointer that writes checkpoints to JSONL files.

    Maintains backward compatibility with the existing session storage format.
    Each checkpoint is serialized as a single JSONL line.
    """

    def __init__(self, claude_dir: Path | None = None) -> None:
        self._claude_dir = claude_dir or (Path.home() / ".claude")
        self._sessions_dir = self._claude_dir / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, thread_id: str) -> Path:
        """Get the JSONL file path for a thread."""
        return self._sessions_dir / f"{thread_id}.jsonl"

    async def aput(
        self,
        config: dict[str, Any],
        checkpoint: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        new_versions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save a checkpoint to JSONL file."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        path = self._session_path(thread_id)

        record = {
            "checkpoint": checkpoint,
            "metadata": metadata or {},
            "thread_id": thread_id,
        }

        # Append as JSONL line
        line = json.dumps(record, ensure_ascii=False, default=str)
        path.write_text(path.read_text(encoding="utf-8") + line + "\n" if path.exists() else line + "\n", encoding="utf-8")

        return config

    async def aget_tuple(self, config: dict[str, Any]) -> dict[str, Any] | None:
        """Get the latest checkpoint for a thread."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        path = self._session_path(thread_id)

        if not path.exists():
            return None

        # Read last line (most recent checkpoint)
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            return None

        # Find the last valid line
        for line_num in range(len(lines), 0, -1):
            line = lines[line_num - 1].strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                return record
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt line %d in session %s", line_num, thread_id)
                continue

        return None

    async def alist(
        self,
        config: dict[str, Any],
        *,
        before: Any = None,
        limit: int | None = None,
        filter_by: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """List checkpoints for a thread."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        path = self._session_path(thread_id)

        if not path.exists():
            return []

        checkpoints: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                checkpoints.append(record)
            except json.JSONDecodeError:
                continue

        if limit:
            checkpoints = checkpoints[-limit:]

        return checkpoints

    def list_sessions(self) -> list[str]:
        """List all available session IDs, sorted by mtime descending."""
        if not self._sessions_dir.exists():
            return []

        sessions = []
        for path in self._sessions_dir.glob("*.jsonl"):
            sessions.append((path.stat().st_mtime, path.stem))

        sessions.sort(reverse=True)
        return [s[1] for s in sessions]
