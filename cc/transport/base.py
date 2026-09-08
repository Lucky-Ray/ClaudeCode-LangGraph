"""Base transport protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cc.events import HarnessEvent


@runtime_checkable
class EventTransport(Protocol):
    """A consumer of standardized harness events."""

    def handle_event(self, event: HarnessEvent) -> None:
        """Consume a single event."""
        ...
