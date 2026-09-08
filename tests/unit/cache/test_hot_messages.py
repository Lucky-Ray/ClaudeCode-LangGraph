"""Tests for HotMessagesCache — Redis-backed recent conversation window (Batch 34)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from cc.cache.hot_messages import HotMessagesCache


class FakeRedis:
    """In-memory Redis for testing (no real Redis needed)."""

    def __init__(self) -> None:
        self._data: dict[str, list[str]] = {}
        self._ttls: dict[str, int] = {}

    def from_url(self, url: str, decode_responses: bool = True) -> "FakeRedis":
        return self

    def ping(self) -> bool:
        return True

    def lpush(self, key: str, value: str) -> None:
        if key not in self._data:
            self._data[key] = []
        self._data[key].insert(0, value)

    def ltrim(self, key: str, start: int, end: int) -> None:
        if key in self._data:
            self._data[key] = self._data[key][start:end + 1]

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        if key not in self._data:
            return []
        return self._data[key][start:end + 1]

    def expire(self, key: str, ttl: int) -> None:
        self._ttls[key] = ttl

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
        self._ttls.pop(key, None)


class FakeHotMessagesCache(HotMessagesCache):
    """HotMessagesCache with fake Redis injected."""

    def __init__(self, window: int = 6, ttl: int = 86400) -> None:
        super().__init__(redis_url="fake://", window=window, ttl=ttl)
        self._client = FakeRedis()
        self._available = True


@pytest.fixture
def cache() -> FakeHotMessagesCache:
    return FakeHotMessagesCache()


def _msg_dict(role: str, content: str) -> dict[str, Any]:
    return {"type": role, "content": content}


class TestAppendAndGet:
    """Test append → get roundtrip."""

    def test_append_and_get(self, cache):
        """Append a message, then retrieve it."""
        msg = _msg_dict("human", "hello")
        cache.append("session1", msg)
        result = cache.get("session1")
        assert result is not None
        assert len(result) == 1
        assert result[0]["content"] == "hello"

    def test_multiple_appends(self, cache):
        """Multiple appends preserve order (most recent first)."""
        for i in range(5):
            cache.append("s1", _msg_dict("human", f"msg {i}"))
        result = cache.get("s1")
        assert result is not None
        # Most recent first (LPUSH inserts at head)
        assert result[0]["content"] == "msg 4"
        assert result[-1]["content"] == "msg 0"

    def test_window_trimming(self, cache):
        """Messages beyond window*2 are trimmed."""
        small_cache = FakeHotMessagesCache(window=3)  # window=3 → max 6 messages
        for i in range(10):
            small_cache.append("s1", _msg_dict("human", f"msg {i}"))
        result = small_cache.get("s1")
        assert result is not None
        assert len(result) <= 6  # Truncated to window*2


class TestWarm:
    """Test warm-up from session backend load."""

    def test_warm_populates_cache(self, cache):
        """warm() writes last N groups into cache."""
        msgs = [_msg_dict("human", f"msg {i}") for i in range(20)]
        cache.warm("s1", msgs)
        result = cache.get("s1")
        assert result is not None
        # Should only have window*2 = 12 messages
        assert len(result) <= 12

    def test_warm_replaces_existing(self, cache):
        """warm() deletes old data before writing."""
        cache.append("s1", _msg_dict("human", "old"))
        new_msgs = [_msg_dict("human", "new 0"), _msg_dict("ai", "new 1")]
        cache.warm("s1", new_msgs)
        result = cache.get("s1")
        assert result is not None
        assert "old" not in [m["content"] for m in result]


class TestClear:
    """Test /clear command behavior."""

    def test_clear_removes_data(self, cache):
        """clear() deletes the Redis key."""
        cache.append("s1", _msg_dict("human", "hello"))
        cache.clear("s1")
        result = cache.get("s1")
        assert result is None


class TestFallback:
    """Test fallback when Redis unavailable."""

    def test_get_returns_none_when_unavailable(self):
        """get() returns None when Redis unavailable (caller fallback)."""
        cache = HotMessagesCache(redis_url="redis://nonexistent:6379/0")
        # This cache has no real Redis — available=False after _connect
        result = cache.get("s1")
        assert result is None


class TestAvailable:
    """Test availability detection."""

    def test_available_property(self, cache):
        """available property reflects Redis connectivity."""
        assert cache.available is True

    def test_unavailable_cache(self):
        """Cache with no Redis reports unavailable."""
        # Use real HotMessagesCache with no Redis server
        cache = HotMessagesCache(redis_url="redis://nonexistent:6379/0")
        assert cache.available is False