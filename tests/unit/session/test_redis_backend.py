"""Tests for RedisBackend using an injected in-memory fake client (Batch 13).

No real Redis server or 'redis' package is required — the backend accepts any
client implementing get/set/delete/scan_iter.
"""

from __future__ import annotations

from typing import Any, Iterator

from cc.models.messages import Message, UserMessage
from cc.session.base import SessionData
from cc.session.redis_backend import RedisBackend


class FakeRedis:
    """Minimal in-memory stand-in for redis.Redis (subset used by RedisBackend)."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    def delete(self, *keys: str) -> None:
        for k in keys:
            self.store.pop(k, None)

    def scan_iter(self, match: str = "*") -> Iterator[str]:
        prefix = match.rstrip("*")
        for k in list(self.store.keys()):
            if k.startswith(prefix):
                yield k


def _backend() -> RedisBackend:
    return RedisBackend(client=FakeRedis())


class TestRedisBackend:
    async def test_save_and_load(self) -> None:
        backend = _backend()
        messages: list[Message] = [UserMessage(content="hello")]
        await backend.save("s1", SessionData(session_id="s1", messages=messages))
        loaded = await backend.load("s1")
        assert loaded is not None
        assert loaded.session_id == "s1"
        assert len(loaded.messages) == 1
        assert isinstance(loaded.messages[0], UserMessage)

    async def test_load_missing_returns_none(self) -> None:
        backend = _backend()
        assert await backend.load("nope") is None

    async def test_delete(self) -> None:
        backend = _backend()
        await backend.save("s1", SessionData(session_id="s1", messages=[UserMessage(content="x")]))
        await backend.delete("s1")
        assert await backend.load("s1") is None

    async def test_list_sessions(self) -> None:
        backend = _backend()
        await backend.save("a", SessionData(session_id="a", messages=[UserMessage(content="x")]))
        await backend.save("b", SessionData(session_id="b", messages=[UserMessage(content="y")]))
        metas = await backend.list_sessions()
        ids = {m.session_id for m in metas}
        assert ids == {"a", "b"}

    async def test_metadata_round_trip(self) -> None:
        backend = _backend()
        data = SessionData(
            session_id="s1",
            messages=[UserMessage(content="x")],
            metadata={"compaction_summary": "earlier context"},
        )
        await backend.save("s1", data)
        loaded = await backend.load("s1")
        assert loaded is not None
        assert loaded.metadata.get("compaction_summary") == "earlier context"


class TestRedisBackendKeyPrefix:
    async def test_custom_prefix_isolated(self) -> None:
        client = FakeRedis()
        b1 = RedisBackend(client=client, key_prefix="ns1:")
        b2 = RedisBackend(client=client, key_prefix="ns2:")
        await b1.save("s", SessionData(session_id="s", messages=[UserMessage(content="1")]))
        await b2.save("s", SessionData(session_id="s", messages=[UserMessage(content="2")]))
        assert (await b1.load("s")).messages[0].content == "1"  # type: ignore[union-attr]
        assert (await b2.load("s")).messages[0].content == "2"  # type: ignore[union-attr]
