"""Tests for cc.transport.embedded — EmbeddedTransport."""

from __future__ import annotations

import asyncio

import pytest

from cc.events import HarnessEvent
from cc.transport.embedded import EmbeddedTransport


class TestEmbeddedTransport:
    @pytest.mark.asyncio
    async def test_send_and_consume_events(self) -> None:
        transport = EmbeddedTransport()
        event = HarnessEvent.text_delta("hello")
        await transport.send_event(event)
        transport.close()

        received = []
        async for e in transport.events():
            received.append(e)

        assert len(received) == 1
        assert received[0].kind.value == "text_delta"

    @pytest.mark.asyncio
    async def test_handle_event_sync(self) -> None:
        transport = EmbeddedTransport()
        event = HarnessEvent.text_delta("sync test")
        transport.handle_event(event)
        transport.close()

        received = []
        async for e in transport.events():
            received.append(e)

        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_close_stops_iteration(self) -> None:
        transport = EmbeddedTransport()
        transport.close()

        received = []
        async for e in transport.events():
            received.append(e)

        assert received == []

    @pytest.mark.asyncio
    async def test_events_after_close_are_dropped(self) -> None:
        transport = EmbeddedTransport()
        transport.close()
        # Should not raise, just drop silently
        await transport.send_event(HarnessEvent.text_delta("dropped"))
        transport.handle_event(HarnessEvent.text_delta("also dropped"))

    @pytest.mark.asyncio
    async def test_multiple_events_in_order(self) -> None:
        transport = EmbeddedTransport()
        for i in range(5):
            await transport.send_event(HarnessEvent.text_delta(f"msg-{i}"))
        transport.close()

        received = []
        async for e in transport.events():
            received.append(e)

        assert len(received) == 5
        assert received[0].payload["text"] == "msg-0"
        assert received[4].payload["text"] == "msg-4"
