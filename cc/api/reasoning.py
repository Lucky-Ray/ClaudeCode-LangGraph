"""Reasoning/thinking normalization for OpenAI-compatible providers.

Anthropic streams extended thinking as ``thinking_delta`` events. OpenAI-style
reasoning models (DeepSeek-R1, Kimi, etc.) instead place the chain-of-thought in
a ``reasoning_content`` (or sometimes ``reasoning``) field on the streaming
delta, alongside the regular ``content`` token stream.

These pure helpers normalize the heterogeneous delta shapes — duck-typed across
SDK objects and plain dicts — into the single concept CC already understands
(``ThinkingDelta`` / ``ThinkingBlock``). Keeping them free of any SDK import
makes the mapping trivially unit-testable.
"""

from __future__ import annotations

from typing import Any

# Field names different OpenAI-compatible providers use for the reasoning trace.
_REASONING_FIELDS = ("reasoning_content", "reasoning")


def _get(obj: Any, name: str) -> Any:
    """Read ``name`` from a dict key or an object attribute, else ``None``."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def extract_reasoning_delta(delta: Any) -> str | None:
    """Return the reasoning-trace text on ``delta``, or ``None`` if absent.

    Accepts a streaming ``choices[].delta`` as either an SDK object or a dict.
    Checks ``reasoning_content`` first (DeepSeek/Kimi), then ``reasoning``.
    Empty strings are treated as "no reasoning this chunk" and yield ``None``.
    """
    for field in _REASONING_FIELDS:
        value = _get(delta, field)
        if isinstance(value, str) and value:
            return value
    return None


def extract_content_delta(delta: Any) -> str | None:
    """Return the visible content text on ``delta``, or ``None`` if absent."""
    value = _get(delta, "content")
    if isinstance(value, str) and value:
        return value
    return None


def iter_tool_call_deltas(delta: Any) -> list[dict[str, Any]]:
    """Normalize ``delta.tool_calls`` into a list of plain dicts.

    Each entry has the streaming-friendly shape::

        {"index": int, "id": str | None, "name": str | None, "arguments": str}

    OpenAI streams tool calls incrementally: the first chunk for a given index
    carries ``id``/``function.name`` while later chunks append
    ``function.arguments`` fragments. Callers accumulate by ``index``.
    """
    raw = _get(delta, "tool_calls")
    if not raw:
        return []

    result: list[dict[str, Any]] = []
    for i, call in enumerate(raw):
        index = _get(call, "index")
        if index is None:
            index = i
        function = _get(call, "function")
        result.append(
            {
                "index": int(index),
                "id": _get(call, "id"),
                "name": _get(function, "name"),
                "arguments": _get(function, "arguments") or "",
            }
        )
    return result
