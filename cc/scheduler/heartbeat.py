"""OpenClaw-style heartbeat scheduler for background self-evolution maintenance."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class HeartbeatResult:
    """Summary of one heartbeat tick."""

    lesson_count: int
    consolidated_duplicates: int
    scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_count": self.lesson_count,
            "consolidated_duplicates": self.consolidated_duplicates,
            "scope": self.scope,
        }


async def run_heartbeat_tick(*, scope: str = "/", store: Any | None = None) -> HeartbeatResult:
    """Periodic maintenance: consolidate duplicate experience lessons."""
    from cc.self_improve.experience import ExperienceStore

    target = store or ExperienceStore()
    lessons = await target.list_lessons(scope=scope, limit=10_000)
    removed = await target.consolidate_duplicates(scope=scope)
    if removed:
        logger.info("Heartbeat consolidated %d duplicate experience lessons for scope=%s", removed, scope)
    return HeartbeatResult(
        lesson_count=len(lessons) - removed,
        consolidated_duplicates=removed,
        scope=scope,
    )


class HeartbeatScheduler:
    """Async interval scheduler for background heartbeat ticks."""

    def __init__(self, interval_seconds: int = 3600) -> None:
        self._interval_seconds = max(60, interval_seconds)
        self._task: asyncio.Task | None = None
        self._stopped = False

    async def _loop(self, *, scope: str) -> None:
        while not self._stopped:
            try:
                result = await run_heartbeat_tick(scope=scope)
                logger.debug("Heartbeat tick: %s", result.to_dict())
            except Exception as exc:
                logger.warning("Heartbeat tick failed: %s", exc)
            await asyncio.sleep(self._interval_seconds)

    def start(self, *, scope: str = "/") -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopped = False
        self._task = asyncio.create_task(self._loop(scope=scope))

    async def stop(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
