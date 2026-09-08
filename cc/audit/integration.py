"""Audit integration helpers — wrap LangGraph node functions."""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable, TypeVar

from cc.audit.recorder import NullAuditRecorder, get_audit_recorder

F = TypeVar("F", bound=Callable[..., Any])


def with_audit(node_name: str, fn: F) -> F:
    """Wrap an async node to record audit start/end with unique invocation tokens."""
    @wraps(fn)
    async def wrapper(state: Any, config: Any) -> Any:
        recorder = get_audit_recorder()
        if isinstance(recorder, NullAuditRecorder):
            return await fn(state, config)

        token = await recorder.begin_node(node_name, dict(state) if state else {})
        try:
            result = await fn(state, config)
            after = dict(state) if state else {}
            if isinstance(result, dict):
                after.update(result)
            await recorder.end_node(node_name, after, token=token)
            return result
        except Exception:
            await recorder.end_node(node_name, dict(state) if state else {}, token=token)
            raise

    return wrapper  # type: ignore[return-value]
