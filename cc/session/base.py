"""Session backend protocol definitions.

Defines the abstract interfaces (Protocols) for session persistence and compaction.
Inspired by NooS BaseSessionService / SessionCompactionStrategy patterns.

All backends implement SessionBackend; compaction is handled via CompactionStrategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from cc.models.messages import Message


@dataclass
class SessionData:
    """Complete session state — messages + metadata.

    This is the unit of persistence: backends store/retrieve SessionData.
    """

    session_id: str
    messages: list[Message] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def message_count(self) -> int:
        return len(self.messages)


@dataclass
class SessionMeta:
    """Lightweight session metadata for listing (without loading full messages)."""

    session_id: str
    created_at: str = ""
    updated_at: str = ""
    message_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SessionBackend(Protocol):
    """Session storage backend interface.

    Implementations:
    - JsonlBackend: File-based JSONL (default, backward-compatible)
    - InMemoryBackend: Dict-based, for testing and ephemeral use
    - (Future) RedisBackend: Multi-instance deployments
    """

    async def load(self, session_id: str) -> SessionData | None:
        """Load a session by ID. Returns None if not found."""
        ...

    async def save(self, session_id: str, data: SessionData) -> None:
        """Persist session data. Creates or overwrites."""
        ...

    async def delete(self, session_id: str) -> None:
        """Delete a session. No-op if not found."""
        ...

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        """List sessions ordered by recency, up to limit."""
        ...


@runtime_checkable
class CompactionStrategy(Protocol):
    """Strategy for deciding when/how to compact session messages.

    Inspired by NooS SessionCompactionStrategy. Implementations:
    - TokenThresholdStrategy: Compact when estimated tokens exceed threshold
    - MessageCountStrategy: Compact when message count exceeds threshold
    - (Future) SummaryStrategy: Use LLM to generate summary
    """

    def should_compact(self, data: SessionData) -> bool:
        """Return True if this session should be compacted now."""
        ...

    async def compact(self, data: SessionData) -> SessionData:
        """Perform compaction and return new SessionData with fewer messages."""
        ...
