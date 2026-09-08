"""Session recording — structured conversation event logging for audit/replay.

Records user inputs and optionally agent outputs as structured events,
appended to a JSONL file alongside the session. Three modes:

- off:          No recording (default, zero overhead)
- input_only:   Record user prompts only
- input_output: Record user prompts + assistant text + tool calls/results

Events are written incrementally (append-only), so a crash during
recording doesn't lose prior events. The recording file lives at:
  ~/.claude/projects/{project_hash}/sessions/{session_id}.recording.jsonl

Inspired by NooS SessionRecorder / SessionEventFactory, simplified for CC's
event model (QueryEvent rather than InvocationContext).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ── Types ──────────────────────────────────────────────────────────────────────

SessionRecordingMode = str  # "off" | "input_only" | "input_output"


@dataclass
class SessionEvent:
    """A single structured event in a session recording."""

    event_type: str  # "user_input" | "assistant_response" | "tool_call" | "tool_result" | "thinking"
    timestamp: float = field(default_factory=time.time)
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
        }
        if self.content:
            d["content"] = self.content
        if self.metadata:
            d["metadata"] = self.metadata
        return d


# ── SessionEventFactory ───────────────────────────────────────────────────────

class SessionEventFactory:
    """Creates SessionEvent instances from different data sources."""

    @staticmethod
    def from_user_input(text: str, session_id: str = "") -> SessionEvent:
        return SessionEvent(
            event_type="user_input",
            content=text[:10000],
            metadata={"session_id": session_id},
        )

    @staticmethod
    def from_assistant_response(
        text: str,
        stop_reason: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        session_id: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> SessionEvent:
        metadata: dict[str, Any] = {
            "session_id": session_id,
            "stop_reason": stop_reason,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if tool_calls:
            metadata["tool_calls"] = [
                {"name": tc.get("name", ""), "args_preview": str(tc.get("args", ""))[:500]}
                for tc in tool_calls
            ]
        return SessionEvent(
            event_type="assistant_response",
            content=text[:10000],
            metadata=metadata,
        )

    @staticmethod
    def from_tool_call(
        tool_name: str,
        tool_input: dict[str, Any] | None = None,
        session_id: str = "",
    ) -> SessionEvent:
        return SessionEvent(
            event_type="tool_call",
            content=f"Calling {tool_name}",
            metadata={
                "session_id": session_id,
                "tool_name": tool_name,
                "input_preview": str(tool_input or {})[:500],
            },
        )

    @staticmethod
    def from_tool_result(
        tool_name: str,
        result: str,
        is_error: bool = False,
        session_id: str = "",
    ) -> SessionEvent:
        return SessionEvent(
            event_type="tool_result",
            content=result[:5000],
            metadata={
                "session_id": session_id,
                "tool_name": tool_name,
                "is_error": is_error,
            },
        )

    @staticmethod
    def from_query_event(event: Any, mode: SessionRecordingMode) -> SessionEvent | None:
        """Convert a QueryEvent to a SessionEvent, respecting mode.

        Returns None if the event should not be recorded under the given mode.
        """
        from cc.core.events import (
            TextDelta,
            ThinkingDelta,
            ToolUseStart,
            ToolResultReady,
            TurnComplete,
            ErrorEvent,
        )

        if isinstance(event, TextDelta):
            if mode == "input_output":
                return SessionEvent(
                    event_type="assistant_response",
                    content=event.text[:10000],
                    metadata={"source": "text_delta"},
                )
            return None

        if isinstance(event, ThinkingDelta):
            if mode == "input_output":
                return SessionEvent(
                    event_type="thinking",
                    content=event.text[:10000],
                    metadata={"source": "thinking_delta"},
                )
            return None

        if isinstance(event, ToolUseStart):
            if mode == "input_output":
                return SessionEvent(
                    event_type="tool_call",
                    content=f"Calling {event.tool_name}",
                    metadata={
                        "source": "tool_use_start",
                        "tool_name": event.tool_name,
                        "input_preview": str(event.input)[:500] if event.input else "",
                    },
                )
            return None

        if isinstance(event, ToolResultReady):
            if mode == "input_output":
                return SessionEvent(
                    event_type="tool_result",
                    content=(event.content or "")[:5000],
                    metadata={
                        "source": "tool_result_ready",
                        "is_error": event.is_error,
                    },
                )
            return None

        if isinstance(event, TurnComplete):
            if mode == "input_output":
                usage_meta = {}
                if event.usage:
                    usage_meta = {
                        "input_tokens": event.usage.input_tokens,
                        "output_tokens": event.usage.output_tokens,
                    }
                return SessionEvent(
                    event_type="assistant_response",
                    content="[turn_complete]",
                    metadata={
                        "source": "turn_complete",
                        "stop_reason": event.stop_reason,
                        **usage_meta,
                    },
                )
            return None

        if isinstance(event, ErrorEvent):
            if mode == "input_output":
                return SessionEvent(
                    event_type="assistant_response",
                    content=event.message[:5000],
                    metadata={
                        "source": "error_event",
                        "is_recoverable": event.is_recoverable,
                    },
                )
            return None

        return None


# ── SessionRecorder ───────────────────────────────────────────────────────────

class SessionRecorder:
    """Records structured events during a session based on the configured mode.

    Events are stored both in memory (for to_dicts() access) and persisted
    incrementally to a JSONL file (for crash safety).
    """

    def __init__(
        self,
        mode: SessionRecordingMode = "off",
        sessions_dir: Path | None = None,
    ) -> None:
        self._mode = mode
        self._events: list[SessionEvent] = []
        self._sessions_dir = sessions_dir
        self._open_files: dict[str, Any] = {}

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def events(self) -> list[SessionEvent]:
        return self._events

    def is_recording(self) -> bool:
        return self._mode != "off"

    def record_user_input(self, text: str, session_id: str = "") -> None:
        """Record a user input event."""
        if not self.is_recording():
            return
        event = SessionEventFactory.from_user_input(text, session_id)
        self._append(session_id, event)

    def record_assistant_response(
        self,
        text: str,
        stop_reason: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        session_id: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Record an assistant response event (input_output mode only)."""
        if self._mode != "input_output":
            return
        event = SessionEventFactory.from_assistant_response(
            text, stop_reason, tool_calls, session_id, input_tokens, output_tokens,
        )
        self._append(session_id, event)

    def record_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any] | None = None,
        session_id: str = "",
    ) -> None:
        """Record a tool call event (input_output mode only)."""
        if self._mode != "input_output":
            return
        event = SessionEventFactory.from_tool_call(tool_name, tool_input, session_id)
        self._append(session_id, event)

    def record_tool_result(
        self,
        tool_name: str,
        result: str,
        is_error: bool = False,
        session_id: str = "",
    ) -> None:
        """Record a tool result event (input_output mode only)."""
        if self._mode != "input_output":
            return
        event = SessionEventFactory.from_tool_result(tool_name, result, is_error, session_id)
        self._append(session_id, event)

    def record_query_event(self, session_id: str, query_event: Any) -> None:
        """Record a QueryEvent if the current mode allows it."""
        if self._mode == "off":
            return
        event = SessionEventFactory.from_query_event(query_event, self._mode)
        if event is not None:
            self._append(session_id, event)

    def _append(self, session_id: str, event: SessionEvent) -> None:
        """Append event to memory list and persist to JSONL file."""
        self._events.append(event)
        try:
            f = self._get_file(session_id)
            f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
            f.flush()
        except Exception as exc:
            logger.debug("Session recording write failed for %s: %s", session_id, exc)

    def _get_file(self, session_id: str):
        """Get or open the recording file for a session."""
        if session_id in self._open_files:
            return self._open_files[session_id]

        path = self._recording_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a", encoding="utf-8")
        self._open_files[session_id] = f
        return f

    def _recording_path(self, session_id: str) -> Path:
        """Return the JSONL path for a session's recording."""
        if self._sessions_dir:
            return self._sessions_dir / f"{session_id}.recording.jsonl"
        from cc.session.paths import get_project_sessions_dir
        from cc.config import get_config

        cfg = get_config()
        cwd = cfg.cwd or str(Path.cwd())
        sessions_dir = get_project_sessions_dir(cwd)
        return sessions_dir / f"{session_id}.recording.jsonl"

    def to_dicts(self) -> list[dict[str, Any]]:
        """Export events as a list of dicts (for serialization)."""
        return [e.to_dict() for e in self._events]

    def clear(self) -> None:
        """Clear in-memory events (does not delete the JSONL file)."""
        self._events.clear()

    def close_session(self, session_id: str) -> None:
        """Close the recording file for a session."""
        f = self._open_files.pop(session_id, None)
        if f:
            try:
                f.close()
            except Exception:
                pass

    def close_all(self) -> None:
        """Close all open recording files."""
        for sid in list(self._open_files):
            self.close_session(sid)


# ── Null recorder (zero overhead when mode=off) ────────────────────────────────

class NullRecorder:
    """No-op recorder used when session recording is off."""

    @property
    def mode(self) -> str:
        return "off"

    @property
    def events(self) -> list[SessionEvent]:
        return []

    def is_recording(self) -> bool:
        return False

    def record_user_input(self, text: str, session_id: str = "") -> None:
        pass

    def record_assistant_response(self, text: str, **kwargs: Any) -> None:
        pass

    def record_tool_call(self, tool_name: str, **kwargs: Any) -> None:
        pass

    def record_tool_result(self, tool_name: str, result: str, **kwargs: Any) -> None:
        pass

    def record_query_event(self, session_id: str, query_event: Any) -> None:
        pass

    def to_dicts(self) -> list[dict[str, Any]]:
        return []

    def clear(self) -> None:
        pass

    def close_session(self, session_id: str) -> None:
        pass

    def close_all(self) -> None:
        pass


# ── Factory function ───────────────────────────────────────────────────────────

def create_session_recorder(
    mode: SessionRecordingMode,
    sessions_dir: Path | None = None,
) -> SessionRecorder | NullRecorder:
    """Create a recorder for the given mode, or NullRecorder when off."""
    if mode == "off":
        return NullRecorder()
    return SessionRecorder(mode=mode, sessions_dir=sessions_dir)
