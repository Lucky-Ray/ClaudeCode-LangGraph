"""Custom LangGraph checkpointer using JSONL checkpoint records."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from cc.session.paths import get_checkpoints_dir, get_sessions_dir

logger = logging.getLogger(__name__)


class JsonlSaver(BaseCheckpointSaver):
    """Custom checkpointer that writes checkpoint records to JSONL files.

    Checkpoints are stored separately from conversation transcripts to avoid
    mixing LangGraph state snapshots with session message JSONL records.
    """

    def __init__(self, claude_dir: Path | None = None) -> None:
        self._claude_dir = claude_dir or (Path.home() / ".claude")
        self._checkpoints_dir = get_checkpoints_dir(self._claude_dir)
        self._legacy_sessions_dir = get_sessions_dir(self._claude_dir)
        self._checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self, thread_id: str) -> Path:
        """Get the JSONL checkpoint file path for a thread."""
        return self._checkpoints_dir / f"{thread_id}.jsonl"

    def _legacy_session_path(self, thread_id: str) -> Path:
        """Get the old mixed-use session JSONL path for backward reads only."""
        return self._legacy_sessions_dir / f"{thread_id}.jsonl"

    def _iter_checkpoint_records(self, thread_id: str) -> list[dict[str, Any]]:
        """Read checkpoint records from the dedicated dir, falling back to legacy files."""
        paths = [self._checkpoint_path(thread_id)]
        legacy_path = self._legacy_session_path(thread_id)
        if not paths[0].exists() and legacy_path.exists():
            paths.append(legacy_path)

        records: list[dict[str, Any]] = []
        for path in paths:
            if not path.exists():
                continue
            for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping corrupt line %d in checkpoint file %s", line_num, path.stem)
                    continue

                if "checkpoint" not in record:
                    continue
                records.append(record)
            if records:
                break
        return records

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        new_versions: dict[str, Any] | None = None,
    ) -> RunnableConfig:
        """Save a checkpoint to JSONL file."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        path = self._checkpoint_path(thread_id)

        record = {
            "checkpoint": checkpoint,
            "metadata": metadata or {},
            "thread_id": thread_id,
        }

        line = json.dumps(record, ensure_ascii=False, default=str)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        path.write_text(existing + line + "\n", encoding="utf-8")

        return config

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Get the latest checkpoint for a thread."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        records = self._iter_checkpoint_records(thread_id)
        if not records:
            return None

        record = records[-1]
        return CheckpointTuple(
            config=config,
            checkpoint=record.get("checkpoint", {}),
            metadata=record.get("metadata", {}),
            parent_config=None,
        )

    async def alist(
        self,
        config: RunnableConfig,
        *,
        before: Any = None,
        limit: int | None = None,
        filter_by: dict[str, Any] | None = None,
    ) -> list[CheckpointTuple]:
        """List checkpoints for a thread."""
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        checkpoints: list[CheckpointTuple] = []
        for record in self._iter_checkpoint_records(thread_id):
            checkpoints.append(CheckpointTuple(
                config=config,
                checkpoint=record.get("checkpoint", {}),
                metadata=record.get("metadata", {}),
                parent_config=None,
            ))

        if limit:
            checkpoints = checkpoints[-limit:]

        return checkpoints

    def list_sessions(self) -> list[str]:
        """List all available session IDs, sorted by mtime descending."""
        if not self._checkpoints_dir.exists():
            return []

        sessions = []
        for path in self._checkpoints_dir.glob("*.jsonl"):
            sessions.append((path.stat().st_mtime, path.stem))

        sessions.sort(reverse=True)
        return [s[1] for s in sessions]
