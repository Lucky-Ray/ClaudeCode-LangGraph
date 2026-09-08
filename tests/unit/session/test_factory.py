"""Tests for session backend factory — strategy wiring (Batch 12).

Verifies create_backend assembles the correct compaction strategy and
propagates check_interval to the CompactingBackend wrapper.
"""

from __future__ import annotations

from cc.session.compacting import (
    CompactingBackend,
    MessageCountStrategy,
    TokenThresholdStrategy,
)
from cc.session.compaction_strategies import KeepLastNStrategy, SummaryPlusLastNStrategy
from cc.session.factory import SessionConfig, create_backend
from cc.session.jsonl_backend import JsonlBackend
from cc.session.memory_backend import InMemoryBackend


class TestBackendSelection:
    def test_default_is_jsonl_no_compaction(self) -> None:
        backend = create_backend()
        assert isinstance(backend, JsonlBackend)

    def test_memory_backend(self) -> None:
        backend = create_backend(SessionConfig(backend="memory"))
        assert isinstance(backend, InMemoryBackend)


class TestCompactionStrategyWiring:
    def _wrapped(self, strategy_name: str, **kw: object) -> CompactingBackend:
        cfg = SessionConfig(
            backend="memory",
            compaction_enabled=True,
            compaction_strategy=strategy_name,  # type: ignore[arg-type]
            **kw,
        )
        backend = create_backend(cfg)
        assert isinstance(backend, CompactingBackend)
        return backend

    def test_token_threshold_default(self) -> None:
        backend = self._wrapped("token_threshold")
        assert isinstance(backend._strategy, TokenThresholdStrategy)

    def test_message_count(self) -> None:
        backend = self._wrapped("message_count")
        assert isinstance(backend._strategy, MessageCountStrategy)

    def test_keep_last_n(self) -> None:
        backend = self._wrapped("keep_last_n")
        assert isinstance(backend._strategy, KeepLastNStrategy)

    def test_summary_plus_last_n(self) -> None:
        backend = self._wrapped("summary_plus_last_n", compaction_overlap=3)
        assert isinstance(backend._strategy, SummaryPlusLastNStrategy)

    def test_redis_backend(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import cc.session.redis_backend as rb

        class FakeRB:
            def __init__(self, url: str = "") -> None:
                self.url = url

        monkeypatch.setattr(rb, "RedisBackend", FakeRB)
        backend = create_backend(SessionConfig(backend="redis", redis_url="redis://x:1/0"))
        assert isinstance(backend, FakeRB)
        assert backend.url == "redis://x:1/0"

    def test_check_interval_propagated(self) -> None:
        backend = self._wrapped("keep_last_n", compaction_check_interval=5)
        assert backend._check_interval == 5


class TestFromCCConfig:
    def test_maps_fields(self) -> None:
        from cc.config import CCConfig

        cfg = CCConfig(
            session_backend="memory",
            compaction_enabled=True,
            compaction_strategy="summary_plus_last_n",
            compaction_overlap=4,
            compaction_check_interval=2,
        )
        sc = SessionConfig.from_cc_config(cfg)
        assert sc.backend == "memory"
        assert sc.compaction_enabled is True
        assert sc.compaction_strategy == "summary_plus_last_n"
        assert sc.compaction_overlap == 4
        assert sc.compaction_check_interval == 2

        backend = create_backend(sc)
        assert isinstance(backend, CompactingBackend)
        assert isinstance(backend._strategy, SummaryPlusLastNStrategy)
        assert backend._check_interval == 2

