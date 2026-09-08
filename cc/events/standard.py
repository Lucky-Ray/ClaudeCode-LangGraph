"""HarnessEvent — the standard event format for all transports.

Every transport (CLI/SSE/MCP/embedded) consumes HarnessEvent instead of
internal QueryEvent types. This allows adding new transports without
modifying the agent engine.

Inspired by NooS InvocationEvent pattern.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    """Standard event kinds — exhaustive list of harness-level events."""

    # Streaming content
    TEXT_DELTA = "text_delta"
    THINKING_DELTA = "thinking_delta"

    # Tool lifecycle
    TOOL_START = "tool_start"
    TOOL_RESULT = "tool_result"

    # Session lifecycle
    FINAL_OUTPUT = "final_output"
    TURN_COMPLETE = "turn_complete"
    COMPACT_OCCURRED = "compact_occurred"

    # Errors
    ERROR = "error"

    # HITL (future)
    INPUT_REQUIRED = "input_required"
    INPUT_RECEIVED = "input_received"

    # Session management (future)
    SESSION_STARTED = "session_started"
    SESSION_RESUMED = "session_resumed"
    SESSION_END = "session_end"


@dataclass(frozen=True)
class HarnessEvent:
    """Protocol-agnostic event emitted by the harness system.

    All transports consume this unified format:
    - CLI transport: renders with Rich
    - SSE transport: serializes to JSON SSE frames
    - MCP transport: maps to MCP protocol events
    - Embedded: passes directly to caller

    Attributes:
        kind: Event type (from EventKind enum)
        payload: Event-specific data (schema varies by kind)
        timestamp: Unix timestamp (seconds, float)
        metadata: Optional context (session_id, trace_id, etc.)
    """

    kind: EventKind
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for SSE/JSON delivery."""
        result: dict[str, Any] = {
            "kind": self.kind.value,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def text_delta(cls, text: str, **metadata: Any) -> HarnessEvent:
        """Factory: streaming text increment."""
        return cls(
            kind=EventKind.TEXT_DELTA,
            payload={"text": text},
            metadata=metadata or None,
        )

    @classmethod
    def thinking_delta(cls, text: str, **metadata: Any) -> HarnessEvent:
        """Factory: streaming thinking text."""
        return cls(
            kind=EventKind.THINKING_DELTA,
            payload={"text": text},
            metadata=metadata or None,
        )

    @classmethod
    def tool_start(cls, tool_name: str, tool_id: str, input: dict, **metadata: Any) -> HarnessEvent:
        """Factory: tool execution started."""
        return cls(
            kind=EventKind.TOOL_START,
            payload={"tool_name": tool_name, "tool_id": tool_id, "input": input},
            metadata=metadata or None,
        )

    @classmethod
    def tool_result(cls, tool_id: str, content: str, is_error: bool = False, **metadata: Any) -> HarnessEvent:
        """Factory: tool execution completed."""
        return cls(
            kind=EventKind.TOOL_RESULT,
            payload={"tool_id": tool_id, "content": content, "is_error": is_error},
            metadata=metadata or None,
        )

    @classmethod
    def turn_complete(cls, stop_reason: str, input_tokens: int = 0, output_tokens: int = 0, cache_creation_input_tokens: int = 0, cache_read_input_tokens: int = 0, **metadata: Any) -> HarnessEvent:
        """Factory: agent turn finished."""
        return cls(
            kind=EventKind.TURN_COMPLETE,
            payload={
                "stop_reason": stop_reason,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
            },
            metadata=metadata or None,
        )

    @classmethod
    def final_output(cls, final_output: dict[str, Any], **metadata: Any) -> HarnessEvent:
        """Factory: structured final output is ready."""
        return cls(
            kind=EventKind.FINAL_OUTPUT,
            payload=final_output,
            metadata=metadata or None,
        )

    @classmethod
    def error(cls, message: str, is_recoverable: bool = False, **metadata: Any) -> HarnessEvent:
        """Factory: error occurred."""
        return cls(
            kind=EventKind.ERROR,
            payload={"message": message, "is_recoverable": is_recoverable},
            metadata=metadata or None,
        )

    @classmethod
    def compact_occurred(cls, summary_preview: str, **metadata: Any) -> HarnessEvent:
        """Factory: context was compacted."""
        return cls(
            kind=EventKind.COMPACT_OCCURRED,
            payload={"summary_preview": summary_preview},
            metadata=metadata or None,
        )

    @classmethod
    def input_required(
        cls,
        prompt: str,
        interrupt_id: str | None = None,
        choices: list[str] | None = None,
        **metadata: Any,
    ) -> HarnessEvent:
        """Factory: agent needs human input to continue."""
        payload: dict[str, Any] = {"prompt": prompt}
        if interrupt_id:
            payload["interrupt_id"] = interrupt_id
        if choices:
            payload["choices"] = choices
        return cls(
            kind=EventKind.INPUT_REQUIRED,
            payload=payload,
            metadata=metadata or None,
        )

    @classmethod
    def session_end(cls, session_id: str, **metadata: Any) -> HarnessEvent:
        """Factory: session has ended."""
        return cls(
            kind=EventKind.SESSION_END,
            payload={"session_id": session_id},
            metadata=metadata or None,
        )
