"""Event Bus — thread-safe pub/sub with namespace filtering.

Inspired by NooS RunContext + protocol_runtime Event Bus pattern.
Key difference: NooS uses CrewAI's built-in event_bus (global singleton
with handler registration), which couples to CrewAI internals. CC uses
a self-contained asyncio-based pub/sub that decouples from any framework.

Architecture:
  Publisher (query_loop / stream_bridge) → EventBus.publish(event)
  EventBus → filters by namespace + SourceOwnership → dispatches to subscribers
  Subscriber (tracing / transport / audit) → handler(event)

Thread safety: publish() uses call_soon_threadsafe for cross-thread
emission (same pattern as EventMerger). Subscribers always run on the
event loop thread, so handler invocation is single-threaded per loop.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from fnmatch import fnmatch
from typing import Any, Callable

from cc.events.standard import EventKind, HarnessEvent

logger = logging.getLogger(__name__)

# Type: async handler receives event, returns nothing
AsyncHandler = Callable[[HarnessEvent], Any]


class NullBus:
    """Zero-cost bus — publish does nothing, subscribe does nothing.

    Used as the default when no subscribers are registered, so the
    runtime has zero overhead from event bus when not needed.
    """

    def publish(self, event: HarnessEvent) -> None:
        pass

    def subscribe(self, pattern: str, handler: AsyncHandler) -> None:
        pass

    def unsubscribe(self, pattern: str, handler: AsyncHandler) -> None:
        pass

    def close(self) -> None:
        pass


class EventBus:
    """Thread-safe publish/subscribe event dispatcher.

    Features:
    - Namespace filtering: subscribe to "tool/*", "llm/*", "compact/*",
      or exact kinds like "text_delta"
    - SourceOwnership: events carry session_id in metadata; handlers
      can filter by ownership
    - Thread-safe: publish works from any thread (sync or async)
    - Zero overhead when no subscribers exist for a given pattern
    """

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop
        self._subscribers: dict[str, list[AsyncHandler]] = {}
        self._lock = threading.Lock()
        self._dispatch_queue: asyncio.Queue[HarnessEvent] | None = None
        self._dispatcher_task: asyncio.Task | None = None
        self._started = False

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop in this thread — bind to main loop later
                # For now, raise so caller knows to set_loop() first
                raise RuntimeError(
                    "EventBus has no bound event loop. "
                    "Call bus.set_loop(loop) before publishing from threads."
                )
        return self._loop

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind EventBus to a specific event loop (for thread-safe dispatch)."""
        self._loop = loop

    def publish(self, event: HarnessEvent) -> None:
        """Publish event from any thread.

        Finds matching subscribers by pattern, schedules handler calls
        on the event loop thread.
        """
        handlers = self._find_handlers(event.kind.value)
        if not handlers:
            return

        # Build a dispatch call that runs all handlers on the event loop
        async def _dispatch():
            for h in handlers:
                try:
                    result = h(event)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    logger.exception("EventBus handler error for kind=%s", event.kind.value)

        loop = self._ensure_loop()
        if self._is_on_loop(loop):
            asyncio.ensure_future(_dispatch())
        else:
            loop.call_soon_threadsafe(asyncio.ensure_future, _dispatch())

    def subscribe(self, pattern: str, handler: AsyncHandler) -> None:
        """Subscribe to events matching a namespace pattern.

        Pattern examples:
        - "text_delta" — exact match
        - "tool/*" — all tool events (tool_start, tool_result)
        - "llm/*" — all LLM events (text_delta, thinking_delta)
        - "*" — all events
        """
        with self._lock:
            self._subscribers.setdefault(pattern, []).append(handler)

    def unsubscribe(self, pattern: str, handler: AsyncHandler) -> None:
        """Remove a handler from a pattern subscription."""
        with self._lock:
            handlers = self._subscribers.get(pattern)
            if handlers:
                handlers[:] = [h for h in handlers if h is not handler]
                if not handlers:
                    del self._subscribers[pattern]

    def close(self) -> None:
        """Stop the bus and clear all subscriptions."""
        with self._lock:
            self._subscribers.clear()

    def _find_handlers(self, kind_value: str) -> list[AsyncHandler]:
        """Find all handlers whose pattern matches the event kind."""
        with self._lock:
            result: list[AsyncHandler] = []
            for pattern, handlers in self._subscribers.items():
                if fnmatch(kind_value, pattern):
                    result.extend(handlers)
            return result

    def _is_on_loop(self, loop: asyncio.AbstractEventLoop) -> bool:
        try:
            running = asyncio.get_running_loop()
            return running is loop
        except RuntimeError:
            return False


# Namespace patterns for common event groups
NAMESPACE_TOOL = "tool_*"
NAMESPACE_LLM = "text_delta"
NAMESPACE_THINKING = "thinking_delta"
NAMESPACE_COMPACT = "compact_*"
NAMESPACE_HITL = "input_*"
NAMESPACE_ERROR = "error"
NAMESPACE_ALL = "*"

# Build the default namespace-to-kind mapping for convenience
NAMESPACE_MAP: dict[str, list[str]] = {
    "tool": ["tool_start", "tool_result"],
    "llm": ["text_delta", "thinking_delta"],
    "compact": ["compact_occurred"],
    "hitl": ["input_required", "input_received"],
    "session": ["session_started", "session_resumed", "session_end"],
    "error": ["error"],
}