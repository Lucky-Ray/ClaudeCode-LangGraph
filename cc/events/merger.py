"""Thread-safe event merger for cross-thread event emission.

Inspired by NS (noos) EventMerger pattern. Allows sync threads (e.g.,
BashTool running in ThreadPoolExecutor) to safely emit HarnessEvents
to the main async event loop.

Usage:
    merger = EventMerger(asyncio.get_running_loop())

    # From any thread (sync or async):
    merger.emit(HarnessEvent.text_delta("hello"))

    # Consume in the async event loop:
    async for event in merger.stream():
        transport.handle_event(event)
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

from cc.events.standard import EventKind, HarnessEvent

logger = logging.getLogger(__name__)

# Sentinel value to signal stream termination
_STREAM_END = object()


class EventMerger:
    """Thread-safe event collector that bridges sync threads to async consumers.

    Events emitted from any thread are safely queued and can be consumed
    as an async stream on the event loop.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop or asyncio.get_event_loop()
        self._queue: asyncio.Queue[HarnessEvent | object] = asyncio.Queue()
        self._closed = False

    def _is_on_event_loop(self) -> bool:
        """Check if the current thread is the event loop thread."""
        try:
            running = asyncio.get_running_loop()
            return running is self._loop
        except RuntimeError:
            return False

    def emit(self, event: HarnessEvent) -> None:
        """Emit an event from any thread (sync-safe).

        If called from the event loop thread, puts directly.
        If called from another thread, uses call_soon_threadsafe.
        """
        if self._closed:
            return

        if self._is_on_event_loop():
            self._queue.put_nowait(event)
        else:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, event)

    def close(self) -> None:
        """Signal end of stream. After this, stream() will terminate."""
        self._closed = True
        if self._is_on_event_loop():
            self._queue.put_nowait(_STREAM_END)
        else:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, _STREAM_END)

    async def stream(self) -> AsyncIterator[HarnessEvent]:
        """Consume events as an async iterator. Terminates when close() is called."""
        while True:
            item = await self._queue.get()
            if item is _STREAM_END:
                break
            yield item  # type: ignore[misc]

    @property
    def pending_count(self) -> int:
        """Number of events waiting to be consumed."""
        return self._queue.qsize()
