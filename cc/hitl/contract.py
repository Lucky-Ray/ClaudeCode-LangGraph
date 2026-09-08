"""Shared HITL contract for CLI and Web flows."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class InterruptRequest:
    """A request for human input."""

    question: str
    choices: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterruptResponse:
    """A human response to an interrupt request."""

    value: str
    responded_at: float = field(default_factory=time)


@runtime_checkable
class InterruptManager(Protocol):
    """Interface for pause/resume interaction across transports."""

    async def request_input(self, request: InterruptRequest) -> InterruptResponse:
        ...
