"""Routing functions for LangGraph conditional edges."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END

from cc.langgraph.state import AgentState


def route_after_compact_check(state: AgentState) -> str:
    """Route after compact_check node.

    If auto-compact was triggered (state indicates need), go to compact.
    Otherwise go to agent.
    """
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import should_auto_compact

    messages = state.get("messages", [])
    context_window = state.get("context_window", 200_000)
    compact_consecutive_failures = state.get("compact_consecutive_failures", 0)

    api_msgs = []
    for m in messages:
        if hasattr(m, "to_api_dict"):
            api_msgs.append(m.to_api_dict())
        elif hasattr(m, "content"):
            api_msgs.append({"role": getattr(m, "type", "unknown"), "content": m.content if isinstance(m.content, str) else str(m.content)})
        else:
            api_msgs.append({"role": "unknown", "content": str(m)})
    estimated_tokens = estimate_messages_tokens(api_msgs)

    if should_auto_compact(estimated_tokens, context_window, compact_consecutive_failures):
        return "compact"

    # Route to rag_retrieval if enabled, otherwise directly to agent
    rag_mode = state.get("rag_memory_mode", "full")
    if rag_mode != "full":
        return "rag_retrieval"

    return "agent"


def route_after_agent(state: AgentState) -> str:
    """Route after agent node.

    If the last message has tool_calls, go to error_recovery check.
    If there was an error, go to error_recovery.
    Otherwise, end the turn.
    """
    last_error = state.get("last_error")

    # Check for errors first
    if last_error is not None:
        if last_error.startswith("FATAL:"):
            return END
        return "error_recovery"

    # Check for tool calls
    messages = state.get("messages", [])
    if messages:
        last_msg = messages[-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            return "tools"

    return END


def route_after_error_recovery(state: AgentState) -> str:
    """Route after error_recovery node.

    Based on the updated state after recovery:
    - If error is now None (recovered), go back to agent
    - If has_attempted_reactive_compact is True and prompt_too_long, go to compact
    - If FATAL, end
    """
    last_error = state.get("last_error")

    if last_error is None:
        # Recovered, retry
        return "agent"

    if last_error.startswith("FATAL:"):
        return END

    # Check if we should go to compact (for prompt_too_long)
    if "prompt_too_long" in last_error or "413" in last_error:
        if not state.get("has_attempted_reactive_compact", False):
            return "compact"

    return END


def route_after_tools(state: AgentState) -> str:
    """Route after tools execution (through memory_extract).

    Always go back to compact_check for the next iteration.
    """
    return "compact_check"
