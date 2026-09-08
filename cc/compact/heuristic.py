"""Compaction strategy heuristic — auto-select strategy based on conversation profile.

Inspired by NooS's 3-strategy model, but adds a heuristic that picks
the best strategy based on estimated context pressure. This avoids the
"one strategy for all conversations" problem.

Decision logic:
  - Short conversations (< 10 excess): keep_last_n (fast, simple)
  - Medium conversations (10-30 excess): summary_plus_last_n (good balance)
  - Long conversations (> 30 excess): summary_plus_last_n with overlap
    (best quality, preserves junction context)

The heuristic can be overridden by config (CC_COMPACTION_STRATEGY),
so explicit strategy choice always takes precedence.
"""

from __future__ import annotations

import logging

from cc.session.compaction_strategies import KeepLastNStrategy, SummaryPlusLastNStrategy

logger = logging.getLogger(__name__)


# Thresholds for strategy selection (based on A/B measurement data)
_SHORT_THRESHOLD = 10    # < 10 excess messages → keep_last_n
_MEDIUM_THRESHOLD = 30   # 10-30 excess → summary_plus_last_n
# > 30 excess → summary_plus_last_n with overlap


def select_strategy(
    message_count: int,
    n: int = 20,
    compaction_interval: int = 1,
    overlap_size: int = 2,
    summarize_fn=None,
    force_strategy: str | None = None,
) -> KeepLastNStrategy | SummaryPlusLastNStrategy:
    """Select compaction strategy based on conversation profile.

    Args:
        message_count: Current number of messages in the session
        n: Number of recent messages to always keep
        compaction_interval: How many excess messages before triggering
        overlap_size: Overlap messages for junction context preservation
        summarize_fn: Async LLM summarization function (required for summary strategies)
        force_strategy: Override heuristic, force a specific strategy name

    Returns:
        A CompactionStrategy instance ready for use
    """
    if force_strategy:
        return _build_forced(force_strategy, n, summarize_fn, compaction_interval, overlap_size)

    excess = message_count - n
    if excess <= 0:
        # No compaction needed — return keep_last_n as default (won't trigger)
        return KeepLastNStrategy(n=n)

    if excess < _SHORT_THRESHOLD:
        logger.debug("Heuristic: short conversation (%d excess) → keep_last_n", excess)
        return KeepLastNStrategy(n=n)

    if excess < _MEDIUM_THRESHOLD:
        logger.debug("Heuristic: medium conversation (%d excess) → summary_plus_last_n", excess)
        return SummaryPlusLastNStrategy(
            n=n,
            summarize_fn=summarize_fn,
            compaction_interval=compaction_interval,
            overlap_size=0,  # no overlap for medium conversations
        )

    # Long conversation: best quality with overlap
    logger.debug("Heuristic: long conversation (%d excess) → summary_plus_last_n overlap=%d", excess, overlap_size)
    return SummaryPlusLastNStrategy(
        n=n,
        summarize_fn=summarize_fn,
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


def _build_forced(
    strategy_name: str,
    n: int,
    summarize_fn,
    compaction_interval: int,
    overlap_size: int,
) -> KeepLastNStrategy | SummaryPlusLastNStrategy:
    """Build a specific strategy by name (for config override)."""
    if strategy_name == "keep_last_n":
        return KeepLastNStrategy(n=n)
    elif strategy_name == "summary_plus_last_n":
        return SummaryPlusLastNStrategy(
            n=n,
            summarize_fn=summarize_fn,
            compaction_interval=compaction_interval,
            overlap_size=overlap_size,
        )
    else:
        logger.warning("Unknown strategy '%s', falling back to keep_last_n", strategy_name)
        return KeepLastNStrategy(n=n)