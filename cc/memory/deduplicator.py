"""Memory deduplicator — prevent duplicate and conflicting writes.

Two-level dedup:
1. Exact: content_hash (SHA256[:16]) comparison — O(1) via DB lookup
2. Semantic: vector distance < 0.05 — catches near-duplicates

Conflict resolution for same (name, type, scope):
- KEEP_NEW: overwrite the old entry (default for same-name memories)
- KEEP_OLD: skip the new write (preserve the old)
- MERGE: keep both (rename the new entry)
"""

from __future__ import annotations

import hashlib
import logging
from enum import Enum
from typing import Any

from cc.memory.metadata_schema import MemoryMetadata

logger = logging.getLogger(__name__)


class ConflictResolution(Enum):
    """How to handle a (name, type, scope) collision."""

    KEEP_NEW = "keep_new"   # Overwrite old entry
    KEEP_OLD = "keep_old"   # Skip new write, keep old
    MERGE = "merge"         # Keep both (rename new)


def compute_content_hash(content: str) -> str:
    """SHA256[:16] of content — fast exact dedup key."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def compute_entry_id(scope: str, name: str, type: str) -> str:
    """SHA256[:16] of scope+name+type — unique per (scope, name, type)."""
    return hashlib.sha256(f"{scope}:{name}:{type}".encode("utf-8")).hexdigest()[:16]


async def is_duplicate(
    new_content: str,
    scope: str,
    db_session: Any | None = None,
    vector_backend: Any | None = None,
    embedding_cache: Any | None = None,
) -> tuple[bool, str | None]:
    """Check if new_content duplicates an existing memory.

    Returns (is_duplicate, reason):
    - (True, "exact_match") — same content_hash exists in scope
    - (True, "semantic_match:{id}") — vector distance < 0.05
    - (False, None) — no duplicate found

    Requires either db_session (for exact hash check) or vector_backend
    (for semantic check). Both can be provided for full two-level dedup.
    """
    h = compute_content_hash(new_content)

    # Level 1: Exact content_hash comparison
    if db_session is not None:
        from sqlalchemy import select
        existing = await db_session.execute(
            select(MemoryMetadata).where(
                MemoryMetadata.scope == scope,
                MemoryMetadata.content_hash == h,
                MemoryMetadata.soft_deleted == False,  # noqa: E712
            )
        )
        row = existing.scalar()
        if row:
            return True, "exact_match"

    # Level 2: Semantic dedup (vector distance < 0.05)
    if vector_backend is not None and embedding_cache is not None:
        try:
            embedding = await embedding_cache.embed(new_content)
            results = vector_backend.search(embedding, k=1, scope=scope)
            if results and results[0].get("distance", 1.0) < 0.05:
                return True, f"semantic_match:{results[0]['id']}"
        except Exception as exc:
            logger.debug("Semantic dedup check failed: %s", exc)

    return False, None


def detect_conflict(new: dict, existing: MemoryMetadata) -> ConflictResolution:
    """Determine conflict resolution for same (name, type, scope).

    Default: KEEP_NEW (newer content overwrites older).
    """
    if new["name"] == existing.name and new["type"] == existing.type:
        return ConflictResolution.KEEP_NEW
    return ConflictResolution.MERGE