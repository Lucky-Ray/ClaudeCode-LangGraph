"""Tool result cache — Redis hash for deterministic read-only tool results.

Caches results of deterministic read-only tools (Grep, Glob, FileRead,
Bash whitelist commands) so repeated calls return instantly with 0 token cost.

Key format: cc:tool_result:{tool_name}:{hashed_args}
Value: JSON-serialized tool result
TTL: configurable (default 300s / 5 minutes)

Cache invalidation:
- FileWrite/FileEdit automatically invalidate related FileRead cache
- Bash write commands never cached (is_readonly_command check)
- Redis unavailable → no caching (graceful degradation)
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class ToolResultCache:
    """Redis hash-backed cache for deterministic tool results.

    Only caches results from read-only tools. Write operations bypass cache
    and trigger invalidation.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl: int = 300,  # 5-minute TTL
    ) -> None:
        self._redis_url = redis_url
        self._ttl = ttl
        self._client = None
        self._available = False
        self._connect()

    def _connect(self) -> None:
        """Try to connect to Redis; mark unavailable on failure."""
        try:
            import redis
            self._client = redis.Redis.from_url(self._redis_url, decode_responses=True)
            self._client.ping()
            self._available = True
        except Exception as exc:
            logger.debug("ToolResultCache Redis unavailable: %s", exc)
            self._client = None
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def _cache_key(self, tool_name: str, args: dict[str, Any]) -> str:
        """Generate cache key from tool name and hashed arguments."""
        # Sort args for deterministic hashing
        args_str = json.dumps(args, sort_keys=True, default=str)
        args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
        return f"cc:tool_result:{tool_name}:{args_hash}"

    def get(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """Get cached tool result. Returns None if not cached or unavailable."""
        if not self._available or self._client is None:
            return None

        key = self._cache_key(tool_name, args)
        try:
            result = self._client.get(key)
            if result:
                return result
        except Exception as exc:
            logger.debug("ToolResultCache get failed: %s", exc)

        return None

    def set(self, tool_name: str, args: dict[str, Any], result: str) -> None:
        """Cache a tool result."""
        if not self._available or self._client is None:
            return

        key = self._cache_key(tool_name, args)
        try:
            self._client.setex(key, self._ttl, result)
        except Exception as exc:
            logger.debug("ToolResultCache set failed: %s", exc)

    def invalidate_path(self, path: str) -> int:
        """Invalidate all cache entries related to a file path.

        Scans keys matching cc:tool_result:* and deletes those whose
        cached args contain the given path. Used after FileWrite/FileEdit.
        """
        if not self._available or self._client is None:
            return 0

        invalidated = 0
        try:
            # Scan for tool result keys
            for key in self._client.scan_iter(match="cc:tool_result:*"):
                # Check if key contains the path in its hash
                cached_value = self._client.get(key)
                if cached_value and path in cached_value:
                    self._client.delete(key)
                    invalidated += 1

            # Also invalidate by path hash in the key args
            path_hash = hashlib.sha256(path.encode()).hexdigest()[:16]
            for key in self._client.scan_iter(match=f"cc:tool_result:*{path_hash}*"):
                self._client.delete(key)
                invalidated += 1

        except Exception as exc:
            logger.debug("ToolResultCache invalidate failed: %s", exc)

        return invalidated

    def clear(self) -> None:
        """Clear all tool result cache entries."""
        if not self._available or self._client is None:
            return

        try:
            for key in self._client.scan_iter(match="cc:tool_result:*"):
                self._client.delete(key)
        except Exception as exc:
            logger.debug("ToolResultCache clear failed: %s", exc)