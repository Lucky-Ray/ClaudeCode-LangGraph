"""Orphan cleanup — remove metadata + vector entries for deleted .md files.

When a user manually deletes a .md memory file, the corresponding metadata
row and vector embedding become orphans (file_path points to nonexistent file).
This module scans and cleans up those orphans.

CLI flag: cc --cleanup-memory
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


async def cleanup_orphans(
    cwd: str,
    user_id: str = "",
    db_session: Any | None = None,
    vector_backend: Any | None = None,
) -> int:
    """Remove metadata + vector entries for .md files that no longer exist.

    Scans memory_metadata rows, checks if file_path exists, and deletes
    orphaned entries from both metadata table and vector store.

    Returns count of orphans cleaned up.
    """
    from cc.memory.metadata_schema import MemoryMetadata
    from cc.memory.scope import build_scope
    from sqlalchemy import select

    if db_session is None:
        logger.debug("No db_session available, skipping orphan cleanup")
        return 0

    scope = build_scope(user_id, cwd)
    cleaned = 0

    result = await db_session.execute(
        select(MemoryMetadata).where(
            MemoryMetadata.scope == scope,
            MemoryMetadata.soft_deleted == False,  # noqa: E712
        )
    )
    rows = result.scalars().all()

    for row in rows:
        if row.file_path and not Path(row.file_path).exists():
            # Orphan found — delete from metadata + vector store
            await db_session.delete(row)

            if vector_backend is not None:
                try:
                    if hasattr(vector_backend, "delete_async"):
                        await vector_backend.delete_async(row.id)
                    else:
                        vector_backend.delete(row.id)
                except Exception as exc:
                    logger.debug("Vector delete failed for orphan %s: %s", row.id, exc)

            cleaned += 1
            logger.info("Cleaned orphan: %s (type=%s)", row.name, row.type)

    if cleaned:
        await db_session.commit()

    return cleaned