"""JSONL-based session backend.

Wraps the existing JSONL file persistence logic into the SessionBackend Protocol.
Backward-compatible: module-level functions (save_session, load_session) still work.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cc.models.messages import (
    AssistantMessage,
    CompactBoundaryMessage,
    Message,
    SystemMessage,
    Usage,
    UserMessage,
)
from cc.session.base import SessionBackend, SessionData, SessionMeta
from cc.session.paths import get_sessions_dir

logger = logging.getLogger(__name__)


class JsonlBackend:
    """File-based JSONL session storage.

    Implements SessionBackend Protocol. Each session is stored as a single
    .jsonl file with one message per line.

    When `cwd` is provided and `scope_strategy != "global"`, sessions are
    stored under a project-scoped directory (~/.claude/projects/{hash}/sessions/)
    instead of the global ~/.claude/sessions/. This provides per-project
    session isolation, matching the memory system's behavior.
    """

    def __init__(self, sessions_dir: Path | None = None, cwd: str | None = None, scope_strategy: str = "cwd_only") -> None:
        if sessions_dir is not None:
            self._sessions_dir = sessions_dir
        elif cwd and scope_strategy != "global":
            from cc.session.paths import get_project_sessions_dir
            self._sessions_dir = get_project_sessions_dir(cwd)
        else:
            self._sessions_dir = get_sessions_dir()

    def _session_path(self, session_id: str) -> Path:
        return self._sessions_dir / f"{session_id}.jsonl"

    def load_sync(self, session_id: str) -> SessionData | None:
        """Synchronous wrapper for compatibility callers."""
        path = self._session_path(session_id)
        if not path.exists():
            return None

        messages: list[Message] = []
        for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                msg = _record_to_message(record)
                if msg is not None:
                    messages.append(msg)
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Skipping corrupt line %d in session %s: %s", line_num, session_id, e)

        if not messages:
            return None

        stat = path.stat()
        return SessionData(
            session_id=session_id,
            messages=messages,
            created_at=datetime.fromtimestamp(stat.st_ctime, tz=UTC).isoformat(),
            updated_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
        )

    def save_sync(self, session_id: str, data: SessionData) -> None:
        """Synchronous wrapper for compatibility callers."""
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self._session_path(session_id)

        with path.open("w", encoding="utf-8") as f:
            for msg in data.messages:
                record = _message_to_record(msg)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_sessions_sync(self, limit: int = 20) -> list[SessionMeta]:
        """Synchronous wrapper for compatibility callers."""
        if not self._sessions_dir.is_dir():
            return []

        entries = []
        for p in self._sessions_dir.glob("*.jsonl"):
            stat = p.stat()
            entries.append((stat.st_mtime, SessionMeta(
                session_id=p.stem,
                created_at=datetime.fromtimestamp(stat.st_ctime, tz=UTC).isoformat(),
                updated_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
            )))

        entries.sort(key=lambda x: x[0], reverse=True)
        return [meta for _, meta in entries[:limit]]

    async def load(self, session_id: str) -> SessionData | None:
        """Load session from JSONL file."""
        return self.load_sync(session_id)

    async def save(self, session_id: str, data: SessionData) -> None:
        """Save session to JSONL file."""
        self.save_sync(session_id, data)

    async def delete(self, session_id: str) -> None:
        """Delete session file."""
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        """List sessions sorted by modification time (newest first)."""
        return self.list_sessions_sync(limit)


# --- Serialization helpers (migrated from original storage.py) ---


def _message_to_record(msg: Message) -> dict[str, Any]:
    """Serialize a message to a JSON-safe dict."""
    if isinstance(msg, UserMessage):
        content: Any = (
            msg.content if isinstance(msg.content, str) else [b.to_api_dict() for b in msg.content]
        )
        return {
            "type": "user",
            "content": content,
            "uuid": msg.uuid,
            "timestamp": msg.timestamp,
        }

    if isinstance(msg, AssistantMessage):
        return {
            "type": "assistant",
            "content": [b.to_api_dict() for b in msg.content],
            "uuid": msg.uuid,
            "timestamp": msg.timestamp,
            "stop_reason": msg.stop_reason,
            "usage": {
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            },
            "model": msg.model,
        }

    if isinstance(msg, CompactBoundaryMessage):
        return {
            "type": "compact_boundary",
            "summary": msg.summary,
            "uuid": msg.uuid,
            "timestamp": msg.timestamp,
        }

    if isinstance(msg, SystemMessage):
        return {
            "type": "system",
            "content": msg.content,
            "level": msg.level,
            "uuid": msg.uuid,
            "timestamp": msg.timestamp,
        }

    return {"type": "unknown"}


def _record_to_message(record: dict[str, Any]) -> Message | None:
    """Deserialize a message from a JSON record."""
    msg_type = record.get("type")

    if msg_type == "user":
        content = record["content"]
        if isinstance(content, str):
            user_content: str | list[Any] = content
        else:
            from cc.models.content_blocks import content_block_from_api_dict
            user_content = [content_block_from_api_dict(b) for b in content]
        return UserMessage(
            content=user_content,
            uuid=record.get("uuid", ""),
            timestamp=record.get("timestamp", ""),
        )

    if msg_type == "assistant":
        from cc.models.content_blocks import content_block_from_api_dict
        blocks = [content_block_from_api_dict(b) for b in record.get("content", [])]
        usage_data = record.get("usage", {})
        return AssistantMessage(
            content=blocks,  # type: ignore[arg-type]
            uuid=record.get("uuid", ""),
            timestamp=record.get("timestamp", ""),
            stop_reason=record.get("stop_reason"),
            usage=Usage(
                input_tokens=usage_data.get("input_tokens", 0),
                output_tokens=usage_data.get("output_tokens", 0),
            ),
            model=record.get("model", ""),
        )

    if msg_type == "compact_boundary":
        return CompactBoundaryMessage(
            summary=record["summary"],
            uuid=record.get("uuid", ""),
            timestamp=record.get("timestamp", ""),
        )

    if msg_type == "system":
        return SystemMessage(
            content=record.get("content", ""),
            level=record.get("level", "info"),
            uuid=record.get("uuid", ""),
            timestamp=record.get("timestamp", ""),
        )

    return None


# --- Backward-compatible module-level functions ---
# These delegate to a default JsonlBackend instance.

_default_backend: JsonlBackend | None = None


def _get_default_backend(claude_dir: Path | None = None) -> JsonlBackend:
    global _default_backend
    sessions_dir = get_sessions_dir(claude_dir)
    if _default_backend is None or _default_backend._sessions_dir != sessions_dir:
        _default_backend = JsonlBackend(sessions_dir)
    return _default_backend
