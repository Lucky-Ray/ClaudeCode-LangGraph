"""Tests for EventBus and SourceOwnership.

Covers: pub/sub往返, namespace过滤, thread-safe跨线程publish,
ownership过滤, unsubscribe清理, NullBus零开销.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from cc.events.standard import EventKind, HarnessEvent
from cc.events.bus import EventBus, NullBus, NAMESPACE_TOOL
from cc.events.ownership import SourceOwnership


# --- EventBus tests ---


class TestEventBusPublishSubscribe:
    @pytest.mark.asyncio
    async def test_publish_subscriber_receives_event(self):
        bus = EventBus()
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("text_delta", handler)
        event = HarnessEvent.text_delta("hello", session_id="s1")
        bus.publish(event)

        # Allow async dispatch to complete
        await asyncio.sleep(0.05)
        assert len(received) == 1
        assert received[0].kind == EventKind.TEXT_DELTA

    @pytest.mark.asyncio
    async def test_wildcard_subscriber(self):
        bus = EventBus()
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("*", handler)
        bus.publish(HarnessEvent.text_delta("hi"))
        bus.publish(HarnessEvent.tool_start("bash", "t1", {}))
        bus.publish(HarnessEvent.error("oops"))

        await asyncio.sleep(0.05)
        assert len(received) == 3

    @pytest.mark.asyncio
    async def test_namespace_pattern_tool(self):
        bus = EventBus()
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("tool_*", handler)
        bus.publish(HarnessEvent.text_delta("text"))  # should NOT match
        bus.publish(HarnessEvent.tool_start("bash", "t1", {}))  # matches
        bus.publish(HarnessEvent.tool_result("t1", "ok"))  # matches

        await asyncio.sleep(0.05)
        assert len(received) == 2

    @pytest.mark.asyncio
    async def test_no_subscriber_no_crash(self):
        bus = EventBus()
        bus.publish(HarnessEvent.text_delta("nobody listening"))
        # Should not raise or hang

    @pytest.mark.asyncio
    async def test_multiple_subscribers_same_pattern(self):
        bus = EventBus()
        received_a = []
        received_b = []

        async def handler_a(event: HarnessEvent):
            received_a.append(event)

        async def handler_b(event: HarnessEvent):
            received_b.append(event)

        bus.subscribe("text_delta", handler_a)
        bus.subscribe("text_delta", handler_b)
        bus.publish(HarnessEvent.text_delta("both"))

        await asyncio.sleep(0.05)
        assert len(received_a) == 1
        assert len(received_b) == 1


class TestEventBusUnsubscribe:
    @pytest.mark.asyncio
    async def test_unsubscribe_removes_handler(self):
        bus = EventBus()
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("text_delta", handler)
        bus.unsubscribe("text_delta", handler)

        bus.publish(HarnessEvent.text_delta("after unsub"))
        await asyncio.sleep(0.05)
        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_unsubscribe_only_removes_target_handler(self):
        bus = EventBus()
        received_a = []
        received_b = []

        async def handler_a(event: HarnessEvent):
            received_a.append(event)

        async def handler_b(event: HarnessEvent):
            received_b.append(event)

        bus.subscribe("text_delta", handler_a)
        bus.subscribe("text_delta", handler_b)
        bus.unsubscribe("text_delta", handler_a)

        bus.publish(HarnessEvent.text_delta("only b"))
        await asyncio.sleep(0.05)
        assert len(received_a) == 0
        assert len(received_b) == 1


class TestEventBusThreadSafe:
    @pytest.mark.asyncio
    async def test_publish_from_other_thread(self):
        bus = EventBus()
        bus.set_loop(asyncio.get_running_loop())
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("*", handler)

        def publish_from_thread():
            bus.publish(HarnessEvent.text_delta("from thread"))

        t = threading.Thread(target=publish_from_thread)
        t.start()
        t.join()

        await asyncio.sleep(0.1)
        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_concurrent_publish_from_multiple_threads(self):
        bus = EventBus()
        bus.set_loop(asyncio.get_running_loop())
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("*", handler)

        def publish_n(n):
            for i in range(n):
                bus.publish(HarnessEvent.text_delta(f"msg-{i}"))

        threads = [threading.Thread(target=publish_n, args=(5,)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        await asyncio.sleep(0.2)
        assert len(received) == 15


class TestEventBusClose:
    def test_close_clears_subscriptions(self):
        bus = EventBus()
        async def handler(event: HarnessEvent): pass
        bus.subscribe("*", handler)
        bus.close()
        assert len(bus._subscribers) == 0


# --- NullBus tests ---


class TestNullBus:
    def test_publish_no_op(self):
        bus = NullBus()
        bus.publish(HarnessEvent.text_delta("nobody"))  # no crash

    def test_subscribe_no_op(self):
        bus = NullBus()
        async def handler(event: HarnessEvent): pass
        bus.subscribe("*", handler)  # no crash

    def test_unsubscribe_no_op(self):
        bus = NullBus()
        async def handler(event: HarnessEvent): pass
        bus.unsubscribe("*", handler)  # no crash

    def test_close_no_op(self):
        bus = NullBus()
        bus.close()  # no crash


# --- SourceOwnership tests ---


class TestSourceOwnership:
    def test_owns_matching_session(self):
        ownership = SourceOwnership(session_id="abc-123")
        event = HarnessEvent.text_delta("hello", session_id="abc-123")
        assert ownership.owns(event) is True

    def test_owns_different_session(self):
        ownership = SourceOwnership(session_id="abc-123")
        event = HarnessEvent.text_delta("hello", session_id="xyz-456")
        assert ownership.owns(event) is False

    def test_owns_global_event_no_metadata(self):
        ownership = SourceOwnership(session_id="abc-123")
        event = HarnessEvent.text_delta("hello")  # no metadata
        assert ownership.owns(event) is True

    def test_owns_event_without_session_id(self):
        ownership = SourceOwnership(session_id="abc-123")
        event = HarnessEvent.text_delta("hello", trace_id="t1")  # has metadata but no session_id
        assert ownership.owns(event) is True

    def test_wrap_handler_filters_owned_events(self):
        ownership = SourceOwnership(session_id="s1")
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        wrapped = ownership.wrap(handler)

        # Should receive: matching session + global
        owned_event = HarnessEvent.text_delta("mine", session_id="s1")
        global_event = HarnessEvent.text_delta("global")
        other_event = HarnessEvent.text_delta("other", session_id="s2")

        asyncio.run(wrapped(owned_event))
        asyncio.run(wrapped(global_event))
        asyncio.run(wrapped(other_event))

        assert len(received) == 2

    def test_wrap_preserves_inner_handler(self):
        ownership = SourceOwnership(session_id="s1")
        async def handler(event: HarnessEvent): pass
        wrapped = ownership.wrap(handler)
        assert wrapped._inner is handler
        assert wrapped._ownership is ownership

    def test_repr(self):
        ownership = SourceOwnership(session_id="abc-123")
        assert "abc-123" in repr(ownership)


class TestSourceOwnershipWithEventBus:
    @pytest.mark.asyncio
    async def test_ownership_filter_in_bus_subscription(self):
        bus = EventBus()
        ownership = SourceOwnership(session_id="s1")
        received = []

        async def handler(event: HarnessEvent):
            received.append(event)

        bus.subscribe("*", ownership.wrap(handler))

        bus.publish(HarnessEvent.text_delta("mine", session_id="s1"))
        bus.publish(HarnessEvent.text_delta("other", session_id="s2"))
        bus.publish(HarnessEvent.text_delta("global"))

        await asyncio.sleep(0.1)
        # Should receive "mine" (matching) + "global" (no session_id)
        assert len(received) == 2