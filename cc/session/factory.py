"""Session backend factory.

Creates the appropriate SessionBackend based on configuration.
Supports: jsonl (default), memory, compacting wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from cc.session.base import CompactionStrategy, SessionBackend


@dataclass
class SessionConfig:
    """Configuration for session backend selection."""

    backend: Literal["jsonl", "memory", "redis", "sql"] = "jsonl"
    sessions_dir: Path | None = None
    cwd: str | None = None
    scope_strategy: str = "cwd_only"
    redis_url: str = "redis://localhost:6379/0"
    sql_url: str = "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory"
    compaction_enabled: bool = False
    compaction_strategy: Literal[
        "token_threshold", "message_count", "keep_last_n", "summary_plus_last_n"
    ] = "token_threshold"
    compaction_max_tokens: int = 150_000
    compaction_max_messages: int = 50
    compaction_keep_recent: int = 4
    compaction_check_interval: int = 1
    compaction_overlap: int = 0
    summarize_fn: Callable[[list[Any]], Awaitable[str]] | None = None

    @classmethod
    def from_cc_config(
        cls,
        cfg: Any,
        summarize_fn: Callable[[list[Any]], Awaitable[str]] | None = None,
    ) -> SessionConfig:
        """Build a SessionConfig from a :class:`cc.config.CCConfig` instance."""
        return cls(
            backend=cfg.session_backend,
            sessions_dir=cfg.sessions_dir,
            cwd=getattr(cfg, "cwd", None),
            scope_strategy=getattr(cfg, "scope_strategy", "cwd_only"),
            redis_url=cfg.redis_url,
            sql_url=getattr(cfg, "sql_url", "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory"),
            compaction_enabled=cfg.compaction_enabled,
            compaction_strategy=cfg.compaction_strategy,
            compaction_max_tokens=cfg.compaction_max_tokens,
            compaction_max_messages=cfg.compaction_max_messages,
            compaction_keep_recent=cfg.compaction_keep_recent,
            compaction_check_interval=cfg.compaction_check_interval,
            compaction_overlap=cfg.compaction_overlap,
            summarize_fn=summarize_fn,
        )


def create_backend(config: SessionConfig | None = None) -> SessionBackend:
    """Create a session backend from config.

    Default (no config): JsonlBackend with default paths, no compaction.
    """
    if config is None:
        config = SessionConfig()

    if config.backend == "memory":
        from cc.session.memory_backend import InMemoryBackend
        backend: SessionBackend = InMemoryBackend()
    elif config.backend == "redis":
        from cc.session.redis_backend import RedisBackend
        backend = RedisBackend(url=config.redis_url)
    elif config.backend == "sql":
        from cc.session.sql_backend import SqlBackend
        backend = SqlBackend(url=config.sql_url)
    else:
        from cc.session.jsonl_backend import JsonlBackend
        backend = JsonlBackend(sessions_dir=config.sessions_dir, cwd=config.cwd, scope_strategy=config.scope_strategy)

    if config.compaction_enabled:
        from cc.session.compacting import (
            CompactingBackend,
            MessageCountStrategy,
            TokenThresholdStrategy,
        )

        strategy: CompactionStrategy
        if config.compaction_strategy == "message_count":
            strategy = MessageCountStrategy(
                max_messages=config.compaction_max_messages,
                keep_recent=config.compaction_keep_recent * 2,
            )
        elif config.compaction_strategy == "keep_last_n":
            from cc.session.compaction_strategies import KeepLastNStrategy

            strategy = KeepLastNStrategy(n=config.compaction_keep_recent * 2)
        elif config.compaction_strategy == "summary_plus_last_n":
            from cc.session.compaction_strategies import SummaryPlusLastNStrategy

            strategy = SummaryPlusLastNStrategy(
                n=config.compaction_keep_recent * 2,
                summarize_fn=config.summarize_fn,
                compaction_interval=config.compaction_check_interval,
                overlap_size=config.compaction_overlap,
            )
        else:
            strategy = TokenThresholdStrategy(
                max_tokens=config.compaction_max_tokens,
                keep_recent_turns=config.compaction_keep_recent,
            )

        backend = CompactingBackend(
            inner=backend,
            strategy=strategy,
            check_interval=config.compaction_check_interval,
        )

    return backend
