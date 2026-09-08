"""Enhanced compaction strategies — inspired by NS (noos) compaction patterns.

Provides multiple strategies beyond the basic TokenThresholdStrategy:
- KeepLastNStrategy: Simple drop-oldest, keep last N messages
- SummaryPlusLastNStrategy: LLM-summarize old messages + keep last N
  with configurable compaction_interval and overlap_size

These implement the CompactionStrategy protocol from cc.session.base.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Awaitable

from cc.models.messages import Message
from cc.session.base import CompactionStrategy, SessionData

logger = logging.getLogger(__name__)


class KeepLastNStrategy:
    """Simple compaction: drop oldest messages, keep only the last N.

    No LLM calls — fast and predictable. Use when history is not important.

    Implements CompactionStrategy Protocol.
    """

    def __init__(self, n: int = 20) -> None:
        self._n = n

    def should_compact(self, data: SessionData) -> bool:
        return data.message_count > self._n * 2

    async def compact(self, data: SessionData) -> SessionData:
        kept = data.messages[-self._n:]
        logger.info(
            "KeepLastN: dropped %d messages, kept %d",
            data.message_count - len(kept),
            len(kept),
        )
        return SessionData(
            session_id=data.session_id,
            messages=kept,
            metadata=data.metadata,
            created_at=data.created_at,
            updated_at=data.updated_at,
        )


class SummaryPlusLastNStrategy:
    """Summarize old messages with LLM, keep last N messages intact.

    Inspired by NS SummaryStatePlusLastNEvents pattern.

    Features:
    - compaction_interval: Defer compaction until N messages accumulate beyond
      the threshold (reduces LLM call frequency). Default 1 = compact immediately.
    - overlap_size: Include this many messages from the "keep" tail in the
      summarization input for context continuity. Default 0.

    Implements CompactionStrategy Protocol.
    """

    def __init__(
        self,
        n: int = 20,
        summarize_fn: Callable[[list[Message]], Awaitable[str]] | None = None,
        compaction_interval: int = 1,
        overlap_size: int = 0,
        summary_metadata_key: str = "compaction_summary",
    ) -> None:
        self._n = n
        self._summarize_fn = summarize_fn
        self._interval = max(1, compaction_interval)
        self._overlap = max(0, overlap_size)
        self._summary_key = summary_metadata_key
        self._pending_count = 0

    def should_compact(self, data: SessionData) -> bool:
        excess = data.message_count - self._n
        if excess <= 0:
            return False
        # Only compact when enough excess has accumulated (interval batching)
        self._pending_count = excess
        return excess >= self._interval

    async def compact(self, data: SessionData) -> SessionData:
        total = data.message_count
        keep_start = total - self._n

        # Messages to summarize (old) and keep (recent)
        old_messages = data.messages[:keep_start]
        keep_messages = data.messages[keep_start:]

        # Add overlap for context continuity
        if self._overlap > 0 and keep_messages:
            overlap_msgs = keep_messages[:self._overlap]
            summarize_input = old_messages + overlap_msgs
        else:
            summarize_input = old_messages

        # Generate summary
        if self._summarize_fn and summarize_input:
            try:
                summary = await self._summarize_fn(summarize_input)
            except Exception as e:
                logger.warning("Summarization failed, falling back to simple truncation: %s", e)
                summary = None
        else:
            summary = None

        # Build result
        new_metadata = {**data.metadata}
        if summary:
            new_metadata[self._summary_key] = summary
            logger.info(
                "SummaryPlusLastN: summarized %d messages into %d chars, kept %d",
                len(old_messages), len(summary), len(keep_messages),
            )
        else:
            logger.info(
                "SummaryPlusLastN: dropped %d messages (no summary), kept %d",
                len(old_messages), len(keep_messages),
            )

        self._pending_count = 0

        return SessionData(
            session_id=data.session_id,
            messages=keep_messages,
            metadata=new_metadata,
            created_at=data.created_at,
            updated_at=data.updated_at,
        )
