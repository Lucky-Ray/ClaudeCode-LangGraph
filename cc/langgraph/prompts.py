"""LangChain prompt templates for the agent runtime."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate

from cc.prompts.builder import build_system_prompt


def build_system_messages(
    cwd: str,
    model: str,
    claude_md_content: str | None = None,
    memory_dir: str | None = None,
    memory_index_content: str | None = None,
) -> list[SystemMessage]:
    """Build system messages for the ChatAnthropic model.

    Wraps the existing build_system_prompt() to produce SystemMessage
    instances with optional cache control breakpoints.
    """
    sections = build_system_prompt(
        cwd=cwd,
        model=model,
        claude_md_content=claude_md_content,
        memory_dir=memory_dir,
        memory_index_content=memory_index_content,
    )

    # Split into cacheable and dynamic sections
    # The first N sections are static (cacheable), the rest are dynamic
    CACHEABLE_SECTION_COUNT = 8  # intro through SUMMARIZE_TOOL_RESULTS

    cacheable_text = "\n\n".join(sections[:CACHEABLE_SECTION_COUNT])
    dynamic_text = "\n\n".join(sections[CACHEABLE_SECTION_COUNT:]) if len(sections) > CACHEABLE_SECTION_COUNT else ""

    messages = [
        SystemMessage(
            content=cacheable_text,
            additional_kwargs={"cache_control": {"type": "ephemeral"}},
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
