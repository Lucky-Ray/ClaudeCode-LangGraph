"""Tool audit logger — JSONL audit trail for all tool executions.

Records every tool execution decision (allow/deny/approve) with timing
and context for compliance and debugging.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AuditEntry:
    """A single audit log entry."""

    timestamp: float = field(default_factory=time.time)
    session_id: str = ""
    tool_name: str = ""
    input_hash: str = ""  # SHA-256 of JSON-serialized input (privacy-safe)
    decision: str = ""  # "allow" | "deny" | "approve" | "error"
    duration_ms: float = 0.0
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize to compact JSON line."""
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


class ToolAuditLogger:
    """Append-only JSONL audit logger for tool executions.

    Each invocation appends one line to the audit file with:
    - timestamp
    - session_id (from ExecutionContext if available)
    - tool_name
    - input_hash (SHA-256 of input JSON — never logs raw input)
    - decision (allow/deny/approve/error)
    - duration_ms
    - is_error
    """

    def __init__(self, audit_file: Path | None = None) -> None:
        """Initialize with audit file path.

        Defaults to ~/.cc/audit.jsonl if not specified.
        """
        if audit_file is None:
            audit_file = Path.home() / ".cc" / "audit.jsonl"
        self._audit_file = audit_file
        self._ensure_parent()

    @property
    def audit_file(self) -> Path:
        return self._audit_file

    def _ensure_parent(self) -> None:
        """Ensure the parent directory exists."""
        try:
            self._audit_file.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning("Cannot create audit directory: %s", e)

    @staticmethod
    def _hash_input(tool_input: dict[str, Any]) -> str:
        """Hash tool input for privacy-safe logging."""
        try:
            serialized = json.dumps(tool_input, sort_keys=True, ensure_ascii=False)
            return sha256(serialized.encode()).hexdigest()[:16]
        except (TypeError, ValueError):
            return "unhashable"

    def _get_session_id(self) -> str:
        """Try to get session_id from ExecutionContext."""
        try:
            from cc.context import get_context
            ctx = get_context()
            return ctx.session_id or ""
        except Exception:
            return ""

    def log(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        decision: str,
        duration_ms: float = 0.0,
        is_error: bool = False,
        **metadata: Any,
    ) -> None:
        """Append an audit entry to the log file."""
        entry = AuditEntry(
            session_id=self._get_session_id(),
            tool_name=tool_name,
            input_hash=self._hash_input(tool_input),
            decision=decision,
            duration_ms=duration_ms,
            is_error=is_error,
            metadata=metadata,
        )

        try:
            with self._audit_file.open("a", encoding="utf-8") as f:
                f.write(entry.to_json() + "\n")
        except OSError as e:
            logger.warning("Failed to write audit log: %s", e)

    def log_allow(
        self, tool_name: str, tool_input: dict[str, Any], duration_ms: float = 0.0, is_error: bool = False
    ) -> None:
        """Shortcut: log an allowed execution."""
        self.log(tool_name, tool_input, "allow", duration_ms=duration_ms, is_error=is_error)

    def log_deny(self, tool_name: str, tool_input: dict[str, Any], reason: str = "") -> None:
        """Shortcut: log a denied execution."""
        self.log(tool_name, tool_input, "deny", reason=reason)
