"""Prompt cache boundary helpers — OpenClaw / n8n / Hermes alignment.

OpenClaw marks a stable prefix boundary so per-turn dynamic content stays
after the cache breakpoint. n8n strips stale cache_control markers from
loaded history to stay within Anthropic's block limit.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

# OpenClaw-style visible boundary marker (also useful for debugging prompt splits).
SYSTEM_PROMPT_CACHE_BOUNDARY = "\n<!-- CC_CACHE_BOUNDARY -->\n"

MAX_CACHE_CONTROL_BLOCKS = 4


def join_prompt_sections(cacheable: str, dynamic: str) -> str:
    """Join stable and dynamic prompt sections with the cache boundary marker."""
    cacheable = cacheable.strip()
    dynamic = dynamic.strip()
    if cacheable and dynamic:
        return f"{cacheable}{SYSTEM_PROMPT_CACHE_BOUNDARY}{dynamic}"
    return cacheable or dynamic


def split_prompt_at_boundary(prompt: str) -> tuple[str, str]:
    """Split a joined prompt back into cacheable and dynamic sections."""
    if SYSTEM_PROMPT_CACHE_BOUNDARY in prompt:
        cacheable, dynamic = prompt.split(SYSTEM_PROMPT_CACHE_BOUNDARY, 1)
        return cacheable, dynamic
    return prompt, ""


def strip_cache_control_markers(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Remove cache_control metadata from loaded history messages."""
    cleaned: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            kwargs = dict(msg.additional_kwargs or {})
            kwargs.pop("cache_control", None)
            cleaned.append(SystemMessage(content=msg.content, additional_kwargs=kwargs))
            continue
        if isinstance(msg, AIMessage):
            kwargs = dict(msg.additional_kwargs or {})
            kwargs.pop("cache_control", None)
            cleaned.append(AIMessage(
                content=msg.content,
                tool_calls=msg.tool_calls,
                additional_kwargs=kwargs,
                response_metadata=msg.response_metadata,
            ))
            continue
        cleaned.append(msg)
    return cleaned
