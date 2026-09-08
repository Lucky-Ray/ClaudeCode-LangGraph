"""Standard event model for the CC harness system.

HarnessEvent is the protocol-agnostic event format consumed by all transports
(CLI, SSE, MCP server, embedded SDK). Internal QueryEvents are mapped to
HarnessEvent before delivery to any transport.

This decouples the agent engine from rendering/delivery concerns.

Two-level architecture:
  1. Event model layer: HarnessEvent + EventKind (standard.py)
  2. Event dispatch layer: EventBus (bus.py) + SourceOwnership (ownership.py)
     — thread-safe pub/sub with namespace filtering and session-level isolation
"""

from cc.events.standard import HarnessEvent, EventKind
from cc.events.mapper import from_query_event, from_query_events
from cc.events.bus import EventBus, NullBus
from cc.events.ownership import SourceOwnership

__all__ = [
    "EventKind",
    "HarnessEvent",
    "from_query_event",
    "from_query_events",
    "EventBus",
    "NullBus",
    "SourceOwnership",
]
