"""OpenAI-compatible streaming adapter.

Lets CC drive OpenAI-style chat-completion endpoints (DeepSeek, Kimi, vLLM,
Ollama's OpenAI shim, ...) while emitting exactly the same
:class:`~cc.core.events.QueryEvent` stream the Anthropic path produces. The key
addition over a plain OpenAI client is **reasoning support**: providers that
expose a ``reasoning_content`` delta (DeepSeek-R1, Kimi) are normalized into
CC's existing :class:`ThinkingDelta` / :class:`ThinkingBlock` concept.

The ``openai`` SDK is an *optional* dependency, imported lazily inside the
streaming function so importing this module never requires it. The pure
conversion helpers (``to_openai_messages`` / ``to_openai_tools``) have no SDK
dependency and are unit-tested directly.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any

from cc.api.reasoning import (
    extract_content_delta,
    extract_reasoning_delta,
    iter_tool_call_deltas,
)
from cc.core.events import (
    ErrorEvent,
    QueryEvent,
    TextDelta,
    ThinkingDelta,
    ToolUseStart,
    TurnComplete,
)
from cc.models.content_blocks import (
    AssistantContentBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from cc.models.messages import Usage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure conversion helpers (no SDK dependency)
# --------------------------------------------------------------------------- #
def _blocks_text(content: Any) -> str:
    """Flatten Anthropic-style content (str or block list) to plain text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif "text" in block:
                parts.append(block.get("text", ""))
        else:
            parts.append(str(block))
    return "\n".join(p for p in parts if p)


def to_openai_messages(
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Anthropic-format messages + system prompt to OpenAI chat format.

    - ``system`` becomes the leading ``role=system`` message.
    - Assistant ``tool_use`` blocks become ``tool_calls`` with JSON-encoded
      ``arguments``.
    - User ``tool_result`` blocks become standalone ``role=tool`` messages keyed
      by ``tool_call_id``.
    """
    out: list[dict[str, Any]] = []

    system_text = system if isinstance(system, str) else _blocks_text(system)
    if system_text:
        out.append({"role": "system", "content": system_text})

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append(
                            {
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            }
                        )
            else:
                text_parts.append(str(content))

            assistant_msg: dict[str, Any] = {"role": "assistant"}
            assistant_msg["content"] = "\n".join(p for p in text_parts if p) or None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            out.append(assistant_msg)
            continue

        # role == "user" (or anything else treated as user input)
        if isinstance(content, list):
            tool_results = [
                b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"
            ]
            other = [
                b for b in content if not (isinstance(b, dict) and b.get("type") == "tool_result")
            ]
            text = _blocks_text(other)
            if text:
                out.append({"role": "user", "content": text})
            for tr in tool_results:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.get("tool_use_id", ""),
                        "content": _blocks_text(tr.get("content", "")),
                    }
                )
        else:
            out.append({"role": "user", "content": str(content) if content is not None else ""})

    return out


def to_openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Convert Anthropic tool schemas to OpenAI ``function`` tool schemas."""
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object"}),
                },
            }
        )
    return converted


# --------------------------------------------------------------------------- #
# Streaming adapter
# --------------------------------------------------------------------------- #
async def stream_response_openai(
    client: Any,
    *,
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    model: str = "deepseek-reasoner",
    max_tokens: int = 16384,
    reasoning: dict[str, Any] | None = None,
    raise_on_error: bool = False,
) -> AsyncIterator[QueryEvent]:
    """Stream from an OpenAI-compatible endpoint, yielding CC ``QueryEvent``\\s.

    ``reasoning`` is accepted for signature parity with the Anthropic
    ``thinking`` param; reasoning models emit ``reasoning_content`` regardless,
    so it is currently informational only.

    Mirrors :func:`cc.api.claude.stream_response`: emits ``ThinkingDelta`` /
    ``TextDelta`` / ``ToolUseStart`` during the stream and a final
    ``TurnComplete`` (or ``ErrorEvent`` on failure when not re-raising).
    """
    from cc.tracing.span import SpanContext, _emit_span, _exporters

    _span = SpanContext(
        name="llm.call",
        attributes={"model": model, "max_tokens": max_tokens, "provider": "openai"},
    )

    usage = Usage()
    stop_reason = "end_turn"

    def _finalize(error: str | None = None) -> None:
        if error is not None:
            _span.error = error
        else:
            _span.set_attribute("input_tokens", usage.input_tokens)
            _span.set_attribute("output_tokens", usage.output_tokens)
            _span.set_attribute("stop_reason", stop_reason)
        _span.end_time = time.perf_counter()
        if _exporters:
            _emit_span(_span)

    oai_messages = to_openai_messages(messages, system)
    oai_tools = to_openai_tools(tools)

    params: dict[str, Any] = {
        "model": model,
        "messages": oai_messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if oai_tools:
        params["tools"] = oai_tools

    accumulated_text = ""
    accumulated_thinking = ""
    # index -> {"id", "name", "arguments"}
    tool_acc: dict[int, dict[str, Any]] = {}

    try:
        stream = await client.chat.completions.create(**params)
        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                usage.input_tokens = getattr(chunk_usage, "prompt_tokens", 0) or usage.input_tokens
                usage.output_tokens = (
                    getattr(chunk_usage, "completion_tokens", 0) or usage.output_tokens
                )

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)

            reasoning_text = extract_reasoning_delta(delta)
            if reasoning_text:
                accumulated_thinking += reasoning_text
                yield ThinkingDelta(text=reasoning_text)

            content_text = extract_content_delta(delta)
            if content_text:
                accumulated_text += content_text
                yield TextDelta(text=content_text)

            for tc in iter_tool_call_deltas(delta):
                idx = tc["index"]
                slot = tool_acc.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                if tc["id"]:
                    slot["id"] = tc["id"]
                if tc["name"]:
                    slot["name"] = tc["name"]
                slot["arguments"] += tc["arguments"]

            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason:
                stop_reason = "tool_use" if finish_reason == "tool_calls" else "end_turn"

    except Exception as e:  # noqa: BLE001 - normalized to ErrorEvent below
        _finalize(str(e))
        if raise_on_error:
            raise
        yield ErrorEvent(message=str(e), is_recoverable=_is_recoverable(e))
        return

    # Emit completed tool-use starts (after the stream, inputs fully assembled).
    final_content: list[AssistantContentBlock] = []
    if accumulated_thinking:
        final_content.append(ThinkingBlock(thinking=accumulated_thinking))
    if accumulated_text:
        final_content.append(TextBlock(text=accumulated_text))

    for idx in sorted(tool_acc):
        slot = tool_acc[idx]
        try:
            parsed_input = json.loads(slot["arguments"]) if slot["arguments"] else {}
        except json.JSONDecodeError:
            logger.warning("Failed to parse OpenAI tool arguments: %s", slot["arguments"][:200])
            parsed_input = {}
        tool_id = slot["id"] or f"call_{idx}"
        tool_name = slot["name"] or ""
        final_content.append(ToolUseBlock(id=tool_id, name=tool_name, input=parsed_input))
        yield ToolUseStart(tool_name=tool_name, tool_id=tool_id, input=parsed_input)

    if tool_acc:
        stop_reason = "tool_use"

    _finalize()
    yield TurnComplete(stop_reason=stop_reason, usage=usage)


def _is_recoverable(error: Exception) -> bool:
    """Best-effort retryability check for OpenAI/httpx errors (lazy import)."""
    try:
        import openai

        if isinstance(error, openai.APIStatusError):
            return getattr(error, "status_code", 0) in (429, 500, 502, 503, 529)
        if isinstance(error, openai.APIConnectionError):
            return True
    except Exception:  # noqa: BLE001 - openai not installed or unexpected shape
        pass
    return isinstance(error, (TimeoutError, ConnectionError, OSError))
