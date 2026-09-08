from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from cc.langgraph.adapters import prepare_model_messages


def test_prepare_model_messages_adds_cache_control_block() -> None:
    messages = prepare_model_messages(
        [HumanMessage(content="hello")],
        system_prompt="fallback",
        system_prompt_cacheable="stable prefix",
        system_prompt_dynamic="dynamic suffix",
        enable_upstream_cache=True,
    )
    system = messages[0]
    assert isinstance(system, SystemMessage)
    assert isinstance(system.content, list)
    assert system.content[0]["cache_control"] == {"type": "ephemeral"}
    assert system.content[0]["text"] == "stable prefix"
    assert system.content[1]["text"] == "dynamic suffix"
