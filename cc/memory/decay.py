"""Memory decay — time-based scoring factor and soft-delete for stale memories.

Decay factor: reduces relevance score of memories based on how long ago
they were last accessed. Different memory types have different half-lives:
- user/feedback: 90 days (preferences and feedback persist longer)
- project: 30 days (project context changes frequently)
- reference: 180 days (reference materials are stable)
- turn/compact_summary: 14 days (conversation snippets decay fast)

Soft delete: memories not accessed within stale_after days are marked
soft_deleted=true and excluded from retrieval results.

Cleanup runs as a background task (daily scan of memory_metadata table).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, UTC
from typing import Any

logger = logging.getLogger(__name__)

# Half-life in days per memory type
TYPE_HALF_LIVES: dict[str, int] = {
    "user": 90,
    "feedback": 90,
    "project": 30,
    "reference": 180,
    "turn": 14,
    "compact_summary": 14,
}

# Default stale_after threshold (days) per memory type
TYPE_STALE_AFTER: dict[str, int] = {
    "user": 365,      # User preferences persist up to a year
    "feedback": 365,  # Feedback lasts long
    "project": 180,   # Project context stale after 6 months
    "reference": 365, # Reference materials persist
    "turn": 90,       # Conversation snippets stale after 3 months
    "compact_summary": 90,
}

DEFAULT_HALF_LIFE = 30
DEFAULT_STALE_AFTER = 365


def decay_factor(
    last_used_at: datetime | str | None,
    type: str = "project",
    now: datetime | None = None,
) -> float:
    """Compute exponential decay factor based on time since last use.

    Formula: factor = 2^(-elapsed_days / half_life)

    Returns:
        Float between 0.0 and 1.0.
        - 1.0 for recently used memories (elapsed ≈ 0)
        - 0.5 for memories at their half-life age
        - approaching 0.0 for very old memories
    """
    if last_used_at is None:
        return 0.5  # Unknown age → moderate factor

    if isinstance(last_used_at, str):
        try:
            last_used_at = datetime.fromisoformat(last_used_at.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return 0.5

    now = now or datetime.now(UTC)

    # Make both timezone-aware for comparison
    if last_used_at.tzinfo is None:
        last_used_at = last_used_at.replace(tzinfo=UTC)

    elapsed_days = max(0, (now - last_used_at).total_seconds() / 86400)
    half_life = TYPE_HALF_LIVES.get(type, DEFAULT_HALF_LIFE)

    # Exponential decay: 2^(-elapsed/half_life)
    factor = 2.0 ** (-elapsed_days / half_life)
    return max(0.0, min(1.0, factor))


def should_soft_delete(
    last_used_at: datetime | str | None,
    type: str = "project",
    now: datetime | None = None,
) -> bool:
    """Check whether a memory should be soft-deleted based on staleness.

    Returns True if the memory has not been accessed within its
    type-specific stale_after threshold.
    """
    if last_used_at is None:
        return False  # Don't delete memories with unknown age

    if isinstance(last_used_at, str):
        try:
            last_used_at = datetime.fromisoformat(last_used_at.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return False

    now = now or datetime.now(UTC)

    if last_used_at.tzinfo is None:
        last_used_at = last_used_at.replace(tzinfo=UTC)

    elapsed_days = (now - last_used_at).total_seconds() / 86400
    stale_after = TYPE_STALE_AFTER.get(type, DEFAULT_STALE_AFTER)

    return elapsed_days > stale_after


def decay_cleanup(
    db_session: Any | None = None,
    scope: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Scan memory_metadata table and mark stale memories as soft_deleted.

    Runs as a background task (once per day). Scans all non-deleted memories
    and checks should_soft_delete for each.

    Args:
        db_session: SQLAlchemy async session (or None for in-memory scan).
        scope: Optional scope filter for cleanup.
        dry_run: If True, report counts without actually updating records.

    Returns:
        Dict with counts: {marked: N, skipped: N, total_scanned: N}
    """
    now = datetime.now(UTC)
    marked = 0
    skipped = 0
    total = 0

    if db_session is not None:
        # SQLAlchemy-based cleanup
        from sqlalchemy import text, select, update

        try:
            # Scan non-deleted memories
            sql = text("""
                SELECT id, type, last_used_at
                FROM memory_metadata
                WHERE soft_deleted = false
            """)

            async def _run() -> dict[str, int]:
                result = await db_session.execute(sql)
                rows = result.fetchall()

                for row in rows:
                    total += 1
                    mem_type = row[1]
                    last_used = row[2]

                    if should_soft_delete(last_used, mem_type, now):
                        if not dry_run:
                            await db_session.execute(
                                text("UPDATE memory_metadata SET soft_deleted = true WHERE id = :id"),
                                {"id": row[0]},
                            )
                        marked += 1
                    else:
                        skipped += 1

                if not dry_run and marked > 0:
                    await db_session.commit()

                return {"marked": marked, "skipped": skipped, "total_scanned": total}

            # For sync callers, we can't run async — just return counts
            # In production this runs as an async background task
            import asyncio
            return asyncio.run(_run())

        except Exception as exc:
            logger.warning("Decay cleanup failed: %s", exc)
            return {"marked": 0, "skipped": 0, "total_scanned": 0, "error": str(exc)}

    # No DB session — return empty result (no cleanup possible)
    logger.debug("No DB session provided for decay cleanup")
    return {"marked": 0, "skipped": 0, "total_scanned": 0}