"""Hot messages cache — Redis-backed recent conversation window.

Caches the last N message groups (user+assistant pairs) in Redis for fast
per-turn retrieval, avoiding deserialization of the full conversation history.

Key design:
- session backend (jsonl/sql/redis) = source of truth (full history, for resume)
- hot_messages (Redis) = performance layer (last N groups, for API assembly)

Hot_messages is append-only (LPUSH + LTRIM), TTL 24h, and silently degrades
when Redis is unavailable (fallback to in-memory messages_lc[-N:]).

Redis key format: cc:hot_messages:{session_id} (list type)
Serialization: LangChain messages_to_dict / messages_from_dict (JSON)
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class HotMessagesCache:
    """Redis-backed hot messages cache for per-turn API assembly.

    Usage:
        cache = HotMessagesCache(redis_url="redis://localhost:6379/0")
        await cache.append(session_id, message_dict)
        recent = await cache.get(session_id, limit=6)
        await cache.warm(session_id, message_dicts)  # from session backend load
        await cache.clear(session_id)                 # on /clear
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        window: int = 6,
        ttl: int = 86400,
    ) -> None:
        self._redis_url = redis_url
        self._window = window
        self._ttl = ttl
        self._client: Any = None
        self._available: bool | None = None

    def _connect(self) -> None:
        """Lazy-connect to Redis."""
        if self._client is not None:
            return
        try:
            import redis as redis_lib
            self._client = redis_lib.from_url(self._redis_url, decode_responses=True)
            self._client.ping()
            self._available = True
        except Exception as exc:
            logger.debug("Redis unavailable for hot_messages: %s", exc)
            self._client = None
            self._available = False

    def _key(self, session_id: str) -> str:
        return f"cc:hot_messages:{session_id}"

    def append(self, session_id: str, message_dict: dict[str, Any]) -> None:
        """Append a single message to the hot messages list.

        Uses LPUSH (head insert) + LTRIM to maintain window size.
        Silently degrades if Redis unavailable.
        """
        self._connect()
        if not self._available or self._client is None:
            return

        key = self._key(session_id)
        try:
            self._client.lpush(key, json.dumps(message_dict))
            self._client.ltrim(key, 0, self._window * 2 - 1)  # N groups ≈ 2N messages
            self._client.expire(key, self._ttl)
        except Exception as exc:
            logger.debug("hot_messages append failed: %s", exc)

    def get(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]] | None:
        """Get recent messages from cache.

        Returns list of message dicts (most recent first), or None if
        Redis unavailable (caller should fallback to in-memory or session backend).
        """
        self._connect()
        if not self._available or self._client is None:
            return None

        n = limit or self._window * 2
        key = self._key(session_id)
        try:
            raw = self._client.lrange(key, 0, n - 1)
            if not raw:
                return None
            return [json.loads(item) for item in raw]
        except Exception as exc:
            logger.debug("hot_messages get failed: %s", exc)
            return None

    def warm(self, session_id: str, message_dicts: list[dict[str, Any]]) -> None:
        """Warm up cache from session backend load (e.g., after resume).

        Writes the last N groups into Redis. Called once after loading
        full history from session backend.
        """
        self._connect()
        if not self._available or self._client is None:
            return

        key = self._key(session_id)
        # Only keep the last N*2 messages (N groups)
        recent = message_dicts[-(self._window * 2):]
        try:
            # Delete existing and repopulate (most recent first)
            self._client.delete(key)
            for msg_dict in reversed(recent):  # reversed because LPUSH adds to head
                self._client.lpush(key, json.dumps(msg_dict))
            self._client.expire(key, self._ttl)
        except Exception as exc:
            logger.debug("hot_messages warm failed: %s", exc)

    def clear(self, session_id: str) -> None:
        """Clear hot messages for a session (e.g., on /clear command).

        Does NOT delete the session backend data — hot_messages is only
        a performance layer.
        """
        self._connect()
        if not self._available or self._client is None:
            return

        key = self._key(session_id)
        try:
            self._client.delete(key)
        except Exception as exc:
            logger.debug("hot_messages clear failed: %s", exc)

    @property
    def available(self) -> bool:
        """Whether Redis is reachable."""
        self._connect()
        return self._available is True