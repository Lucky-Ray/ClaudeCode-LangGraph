"""Execution context — protocol-agnostic runtime context propagation.

Provides a ContextVar-based ExecutionContext that flows through the entire
call chain (bootstrap → query_loop → tracing → tools → logging). Inspired
by NS (noos) RuntimeContext pattern.

Usage:
    from cc.context import get_context, set_context, execution_context

    # At request entry point (bootstrap, server middleware, etc.)
    with execution_context(session_id="abc", mode="cli"):
        # Anywhere downstream:
        ctx = get_context()
        print(ctx.session_id)  # "abc"
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExecutionContext:
    """Immutable execution context — propagated via ContextVar."""

    session_id: str | None = None
    user_id: str | None = None
    request_id: str | None = None
    trace_id: str | None = None
    mode: str = "cli"  # cli / server / langgraph / embedded
    model: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def with_updates(self, **kwargs: Any) -> ExecutionContext:
        """Return a new context with specified fields replaced."""
        current = {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "mode": self.mode,
            "model": self.model,
            "attributes": {**self.attributes},
        }
        # Merge attributes if provided as dict update
        if "attributes" in kwargs and isinstance(kwargs["attributes"], dict):
            current["attributes"].update(kwargs.pop("attributes"))
        current.update(kwargs)
        return ExecutionContext(**current)


_current_context: ContextVar[ExecutionContext | None] = ContextVar(
    "cc_execution_context", default=None
)


def get_context() -> ExecutionContext | None:
    """Get the current execution context, or None if not set."""
    return _current_context.get()


def set_context(ctx: ExecutionContext) -> Token[ExecutionContext | None]:
    """Set the execution context. Returns a token for resetting."""
    return _current_context.set(ctx)


@contextmanager
def execution_context(**kwargs: Any):
    """Context manager that sets ExecutionContext for the duration of a block.

    Usage:
        with execution_context(session_id="abc", mode="server"):
            # context is available here and in all callees
            ...
    """
    ctx = ExecutionContext(**kwargs)
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)
