"""Embedded SDK Transport — use CC as a library without HTTP.

Allows embedding the CC agent runtime directly into another Python program.
Events are delivered via an async queue rather than HTTP/WebSocket/stdio.

Usage:
    from cc.transport.embedded import EmbeddedTransport, EmbeddedSession

    async def main():
        session = EmbeddedSession()

        # Send a user message
        await session.send("Explain this code: def foo(): pass")

        # Consume events
        async for event in session.events():
            if event.kind == "text_delta":
                print(event.payload["text"], end="")
            elif event.kind == "turn_complete":
                break

    asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cc.events import HarnessEvent
from cc.transport.base import EventTransport

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)


class EmbeddedTransport(EventTransport):
    """Transport that pushes events into an async queue for in-process consumption.

    Unlike SSE/WebSocket transports that serialize over a network connection,
    this transport keeps HarnessEvent objects in memory — zero serialization
    overhead for embedded use cases.
    """

    def __init__(self, queue: asyncio.Queue[HarnessEvent | None] | None = None) -> None:
        self._queue: asyncio.Queue[HarnessEvent | None] = queue or asyncio.Queue()
        self._closed = False

    def handle_event(self, event: HarnessEvent) -> None:
        """Push event to queue (non-blocking). Drops if closed."""
        if self._closed:
            return
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("EmbeddedTransport queue full, dropping event: %s", event.kind)

    async def send_event(self, event: HarnessEvent) -> None:
        """Async version — awaits queue space."""
        if self._closed:
            return
        await self._queue.put(event)

    async def events(self) -> AsyncIterator[HarnessEvent]:
        """Consume events from the queue until closed (sentinel None received)."""
        while True:
            event = await self._queue.get()
            if event is None:
                break
            yield event

    def close(self) -> None:
        """Signal end of stream by enqueueing a sentinel."""
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            pass


@dataclass
class EmbeddedSession:
    """High-level API for using CC as an embedded library.

    Wraps the full agent lifecycle: config → tools → query_loop → events.
    No HTTP server, no CLI — pure programmatic access.

    Example:
        session = EmbeddedSession(model="claude-sonnet-4-20250514")
        await session.send("Hello")
        async for event in session.events():
            ...
    """

    model: str = "claude-sonnet-4-20250514"
    cwd: str = ""
    max_turns: int = 50
    system_prompt: str | None = None
    _transport: EmbeddedTransport = field(default_factory=EmbeddedTransport)
    _session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _messages: list[Any] = field(default_factory=list)
    _initialized: bool = False

    async def _ensure_initialized(self) -> None:
        """Lazy initialization of LLM client and tools."""
        if self._initialized:
            return

        from pathlib import Path

        if not self.cwd:
            self.cwd = str(Path.cwd())

        self._initialized = True

    async def send(self, message: str) -> None:
        """Send a user message and start processing.

        Events will be available via ``events()``. Processing runs as a
        background task so ``send()`` returns immediately.
        """
        await self._ensure_initialized()

        from cc.models.messages import UserMessage

        self._messages.append(UserMessage(content=message))

        # Run query loop in background, feeding events to transport
        asyncio.create_task(self._run_query(message))

    async def _run_query(self, message: str) -> None:
        """Execute the query loop and push events to transport."""
        try:
            from cc.api.client import create_client
            from cc.api.resilience import LLMConfig, ResilientClient
            from cc.config import get_config
            from cc.core.query_loop import query_loop
            from cc.events.mapper import map_query_event
            from cc.prompts.builder import build_system_prompt
            from cc.tools.base import ToolRegistry
            from cc.tools.bash.bash_tool import BashTool
            from cc.tools.file_read.file_read_tool import FileReadTool
            from cc.tools.file_write.file_write_tool import FileWriteTool
            from cc.tools.glob_tool.glob_tool import GlobTool
            from cc.tools.grep_tool.grep_tool import GrepTool

            cfg = get_config()

            # Build minimal tool registry
            registry = ToolRegistry()
            registry.register(BashTool(cwd=self.cwd))
            registry.register(FileReadTool())
            registry.register(FileWriteTool())
            registry.register(GlobTool())
            registry.register(GrepTool())

            # Build client
            client = create_client(api_key=cfg.api_key)
            llm_config = LLMConfig(primary_model=self.model)
            resilient = ResilientClient(client, llm_config)

            # System prompt
            system = self.system_prompt or "\n\n".join(
                build_system_prompt(cwd=self.cwd, model=self.model)
            )

            # call_model closure
            async def call_model(**kwargs: Any) -> Any:
                async for event in resilient.stream(model=self.model, **kwargs):
                    yield event

            # Run query loop, mapping events to HarnessEvent
            async for event in query_loop(
                messages=self._messages,
                system_prompt=system,
                tools=registry,
                call_model=call_model,  # type: ignore[arg-type]
                max_turns=self.max_turns,
            ):
                harness_event = map_query_event(event)
                if harness_event:
                    await self._transport.send_event(harness_event)

        except Exception as e:
            # Push error event
            error_event = HarnessEvent.error(str(e))
            await self._transport.send_event(error_event)
        finally:
            self._transport.close()

    async def events(self) -> AsyncIterator[HarnessEvent]:
        """Consume response events. Yields until processing completes."""
        async for event in self._transport.events():
            yield event

    @property
    def session_id(self) -> str:
        return self._session_id
