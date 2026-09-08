"""User profile migration — one-time migration of user-type memories to profile cache.

CLI flag: cc --migrate-profile
Scans all user-type .md memory files, extracts preference fields,
and writes them to the UserProfileCache Redis hash.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from cc.cache.user_profile import UserProfileCache, extract_preferences
from cc.memory.session_memory import load_memories

logger = logging.getLogger(__name__)


def migrate_user_memories(
    cwd: str,
    user_id: str = "",
    redis_url: str = "redis://localhost:6379/0",
    claude_dir: Path | None = None,
) -> int:
    """Scan all user-type memories and migrate preference fields to profile cache.

    Returns count of memories that contributed preference fields.
    """
    cache = UserProfileCache(redis_url=redis_url)
    if not cache.available:
        logger.warning("Redis unavailable — cannot migrate user profiles")
        return 0

    effective_user_id = user_id or "default"

    # Load all memories
    memories = load_memories(cwd, claude_dir=claude_dir)

    migrated = 0
    for mem in memories:
        if mem.get("type", "") != "user":
            continue

        content = mem.get("content", "")
        if not content:
            continue

        # Extract preferences and merge into profile
        prefs = extract_preferences(content)
        if prefs:
            profile = cache.get(effective_user_id)
            merged = profile.to_dict()
            merged.update(prefs)
            from cc.cache.user_profile import UserProfile
            cache.set(effective_user_id, UserProfile(**merged))
            migrated += 1
            logger.info("Migrated preferences from memory: %s", mem.get("name", "unknown"))

    if migrated > 0:
        logger.info("Migrated %d user memories to profile cache", migrated)
    else:
        logger.info("No user-type memories found to migrate")

    return migrated