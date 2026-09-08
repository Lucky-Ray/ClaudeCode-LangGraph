"""Tests for SessionManager — the CLI<->backend bridge (Batch 14).

Uses the in-memory backend so no files or external services are touched.
Verifies from_config wiring, message-level save/load round-trip, listing and
deletion.
"""

from __future__ import annotations

from cc.models.messages import UserMessage
from cc.session.manager import SessionManager
from cc.session.memory_backend import InMemoryBackend


def _manager() -> SessionManager:
    return SessionManager(InMemoryBackend())


class TestRoundTrip:
    async def test_save_then_load_returns_messages(self) -> None:
        mgr = _manager()
        msgs = [UserMessage(content="hello"), UserMessage(content="world")]
        await mgr.save("s1", msgs)

        loaded = await mgr.load("s1")
        assert loaded is not None
        assert [m.content for m in loaded] == ["hello", "world"]

    async def test_load_missing_returns_none(self) -> None:
        mgr = _manager()
        assert await mgr.load("nope") is None

    async def test_save_overwrites(self) -> None:
        mgr = _manager()
        await mgr.save("s1", [UserMessage(content="first")])
        await mgr.save("s1", [UserMessage(content="second")])
        loaded = await mgr.load("s1")
        assert loaded is not None
        assert [m.content for m in loaded] == ["second"]


class TestListAndDelete:
    async def test_list_returns_metadata(self) -> None:
        mgr = _manager()
        await mgr.save("a", [UserMessage(content="x")])
        await mgr.save("b", [UserMessage(content="y"), UserMessage(content="z")])

        metas = await mgr.list()
        by_id = {m.session_id: m for m in metas}
        assert set(by_id) == {"a", "b"}
        assert by_id["b"].message_count == 2

    async def test_list_respects_limit(self) -> None:
        mgr = _manager()
        for i in range(5):
            await mgr.save(f"s{i}", [UserMessage(content=str(i))])
        assert len(await mgr.list(limit=3)) == 3

    async def test_delete_removes_session(self) -> None:
        mgr = _manager()
        await mgr.save("s1", [UserMessage(content="x")])
        await mgr.delete("s1")
        assert await mgr.load("s1") is None

    async def test_delete_missing_is_noop(self) -> None:
        mgr = _manager()
        await mgr.delete("ghost")  # must not raise


class TestFromConfig:
    def test_builds_memory_backend(self) -> None:
        from cc.config import CCConfig

        cfg = CCConfig(session_backend="memory")
        mgr = SessionManager.from_config(cfg)
        assert isinstance(mgr.backend, InMemoryBackend)

    def test_builds_compacting_backend(self) -> None:
        from cc.config import CCConfig
        from cc.session.compacting import CompactingBackend

        cfg = CCConfig(
            session_backend="memory",
            compaction_enabled=True,
            compaction_strategy="keep_last_n",
        )
        mgr = SessionManager.from_config(cfg)
        assert isinstance(mgr.backend, CompactingBackend)

    def test_default_config_builds_jsonl(self) -> None:
        from cc.config import CCConfig
        from cc.session.jsonl_backend import JsonlBackend

        mgr = SessionManager.from_config(CCConfig())
        assert isinstance(mgr.backend, JsonlBackend)
