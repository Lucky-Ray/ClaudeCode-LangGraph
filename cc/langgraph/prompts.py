"""LangChain prompt templates for the agent runtime."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate

from cc.prompts.builder import build_system_prompt


def system_prompt_sections_from_messages(system_msgs: list[SystemMessage]) -> tuple[str, str]:
    """Split build_system_messages() output into cacheable and dynamic sections."""
    if not system_msgs:
        return "", ""
    first = system_msgs[0]
    cacheable = first.content if isinstance(first.content, str) else str(first.content)
    dynamic_parts: list[str] = []
    for msg in system_msgs[1:]:
        if isinstance(msg.content, str) and msg.content.strip():
            dynamic_parts.append(msg.content)
    return cacheable, "\n\n".join(dynamic_parts)


def build_system_messages(
    cwd: str,
    model: str,
    claude_md_content: str | None = None,
    memory_dir: str | None = None,
    memory_index_content: str | None = None,
    prompt_cache: Any | None = None,
    claude_md_file_hash: str | None = None,
    rag_memory_mode: str = "full",
) -> list[SystemMessage]:
    """Build system messages for the ChatAnthropic model.

    Wraps the existing build_system_prompt() to produce SystemMessage
    instances with optional cache control breakpoints.

    When *prompt_cache* is provided, the static section is served from Redis
    cache if available, and the cache hash is embedded in the returned
    SystemMessage metadata for downstream skip logic.
    """
    sections = build_system_prompt(
        cwd=cwd,
        model=model,
        claude_md_content=claude_md_content,
        memory_dir=memory_dir,
        memory_index_content=memory_index_content,
        prompt_cache=prompt_cache,
        claude_md_file_hash=claude_md_file_hash,
        rag_memory_mode=rag_memory_mode,
    )

    # Compute content hash for skip logic in subsequent turns
    from cc.cache.prompt_hash import compute_content_hash
    cache_hash = compute_content_hash(*sections)

    # Split into cacheable and dynamic sections
    # The first section is the merged static block; the rest are dynamic
    cacheable_text = sections[0] if sections else ""
    dynamic_text = "\n\n".join(sections[1:]) if len(sections) > 1 else ""

    messages = [
        SystemMessage(
            content=cacheable_text,
            additional_kwargs={
                "cache_control": {"type": "ephemeral"},
                "prompt_cache_hash": cache_hash,
            },
        ),
    ]

    if dynamic_text:
        messages.append(SystemMessage(content=dynamic_text))

    return messages


def build_chat_prompt(
    cwd: str,
    model: str,
    claude_md_content: str | None = None,
    memory_dir: str | None = None,
    memory_index_content: str | None = None,
) -> ChatPromptTemplate:
    """Build a ChatPromptTemplate for the agent runtime.

    Uses the existing build_system_prompt() as the content source,
    wrapped in LangChain's prompt template system.
    """
    sections = build_system_prompt(
        cwd=cwd,
        model=model,
        claude_md_content=claude_md_content,
        memory_dir=memory_dir,
        memory_index_content=memory_index_content,
    )

    system_text = "\n\n".join(sections)

    return ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("placeholder", "{messages}"),
    ])
