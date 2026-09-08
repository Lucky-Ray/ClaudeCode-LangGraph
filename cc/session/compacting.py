"""Compacting session backend — decorator pattern.

Wraps any SessionBackend and automatically triggers compaction after save
when the CompactionStrategy says it's time.

Inspired by NooS CompactingSessionService.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from cc.session.base import CompactionStrategy, SessionBackend, SessionData, SessionMeta

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class CompactingBackend:
    """Decorator that adds auto-compaction to any SessionBackend.

    Supports compaction interval: only runs compaction check every N saves
    to reduce overhead. Default interval=1 (check every save).

    Usage:
        backend = CompactingBackend(
            inner=JsonlBackend(),
            strategy=TokenThresholdStrategy(max_tokens=150_000),
            check_interval=3,  # only check every 3rd save
        )
    """

    def __init__(
        self,
        inner: SessionBackend,
        strategy: CompactionStrategy,
        check_interval: int = 1,
    ) -> None:
        self._inner = inner
        self._strategy = strategy
        self._check_interval = max(1, check_interval)
        self._save_count: dict[str, int] = {}  # per-session save counter

    async def load(self, session_id: str) -> SessionData | None:
        return await self._inner.load(session_id)

    async def save(self, session_id: str, data: SessionData) -> None:
        # Increment save counter for this session
        count = self._save_count.get(session_id, 0) + 1
        self._save_count[session_id] = count

        # Only check compaction at interval boundaries
        if count % self._check_interval == 0 and self._strategy.should_compact(data):
            logger.info("Auto-compacting session %s (%d messages)", session_id, data.message_count)
            try:
                data = await self._strategy.compact(data)
            except Exception as e:
                logger.warning("Compaction failed for session %s: %s", session_id, e)
                # Save uncompacted on failure

        await self._inner.save(session_id, data)

    async def delete(self, session_id: str) -> None:
        await self._inner.delete(session_id)

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        return await self._inner.list_sessions(limit)


class TokenThresholdStrategy:
    """Compact when estimated token count exceeds a threshold.

    Implements CompactionStrategy Protocol.
    """

    def __init__(
        self,
        max_tokens: int = 150_000,
        keep_recent_turns: int = 4,
    ) -> None:
        self._max_tokens = max_tokens
        self._keep_recent_turns = keep_recent_turns
        self._compact_fn = None  # Set externally: async (messages) -> messages

    def should_compact(self, data: SessionData) -> bool:
        from cc.api.token_estimation import estimate_messages_tokens
        from cc.models.messages import normalize_messages_for_api

        api_messages = normalize_messages_for_api(data.messages)
        estimated = estimate_messages_tokens(api_messages)
        return estimated >= self._max_tokens

    async def compact(self, data: SessionData) -> SessionData:
        """Compact using the registered compact function."""
        if self._compact_fn is None:
            # Fallback: just keep recent messages (no summarization)
            keep = self._keep_recent_turns * 2
            if len(data.messages) > keep:
                data.messages = data.messages[-keep:]
            return data

        compacted_messages = await self._compact_fn(data.messages)
        return SessionData(
            session_id=data.session_id,
            messages=compacted_messages,
            metadata=data.metadata,
            created_at=data.created_at,
            updated_at=data.updated_at,
        )


class MessageCountStrategy:
    """Compact when message count exceeds threshold.

    Simpler alternative to TokenThresholdStrategy — no token estimation needed.
    Implements CompactionStrategy Protocol.
    """

    def __init__(self, max_messages: int = 50, keep_recent: int = 8) -> None:
        self._max_messages = max_messages
        self._keep_recent = keep_recent

    def should_compact(self, data: SessionData) -> bool:
        return data.message_count > self._max_messages

    async def compact(self, data: SessionData) -> SessionData:
        # Simple truncation — keep only recent messages
        data.messages = data.messages[-self._keep_recent:]
        return data
