from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage

from cc.prompts.cache_boundary import (
    SYSTEM_PROMPT_CACHE_BOUNDARY,
    join_prompt_sections,
    split_prompt_at_boundary,
    strip_cache_control_markers,
)


def test_join_and_split_prompt_boundary() -> None:
    joined = join_prompt_sections("stable", "dynamic")
    assert SYSTEM_PROMPT_CACHE_BOUNDARY in joined
    cacheable, dynamic = split_prompt_at_boundary(joined)
    assert cacheable == "stable"
    assert dynamic == "dynamic"


def test_strip_cache_control_markers() -> None:
    messages = [
        AIMessage(content="ok", additional_kwargs={"cache_control": {"type": "ephemeral"}}),
        SystemMessage(content="sys", additional_kwargs={"cache_control": {"type": "ephemeral"}}),
    ]
    cleaned = strip_cache_control_markers(messages)
    assert "cache_control" not in cleaned[0].additional_kwargs
    assert "cache_control" not in cleaned[1].additional_kwargs
