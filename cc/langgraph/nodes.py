"""Node functions for the LangGraph agent runtime."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.types import Command

from cc.langgraph.state import AgentState

logger = logging.getLogger(__name__)


async def agent_node(state: AgentState, config: dict[str, Any]) -> dict:
    """Call the LLM with current messages and tools bound.

    This replaces the core of query_loop's "call model" phase.
    The ChatAnthropic model is passed via config["configurable"].
    """
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import should_auto_compact

    configurable = config.get("configurable", {})
    chat_model = configurable.get("chat_model")
    system_prompt = state.get("system_prompt", "")
    current_max_tokens = state.get("current_max_tokens", 16384)
    context_window = state.get("context_window", 200_000)
    compact_consecutive_failures = state.get("compact_consecutive_failures", 0)
    turn_count = state.get("turn_count", 0)
    max_turns = state.get("max_turns", 100)

    # Max turns check
    if turn_count >= max_turns:
        return {
            "last_error": None,
        }

    # Estimate tokens before calling model
    messages = state.get("messages", [])
    estimated_tokens = estimate_messages_tokens(
        [m.to_api_dict() if hasattr(m, "to_api_dict") else str(m) for m in messages]
    )

    # Auto-compact is handled by the compact_check node, not here

    # Build messages for the model
    from cc.langgraph.adapters import prepare_model_messages
    model_messages = prepare_model_messages(messages, system_prompt)

    # Call the model with streaming
    try:
        tools = configurable.get("tools", [])
        bound = chat_model.bind_tools(tools) if tools else chat_model

        response = await bound.ainvoke(
            model_messages,
            config={"max_tokens": current_max_tokens},
        )

        return {
            "messages": [response],
            "turn_count": turn_count + 1,
            "last_error": None,
        }
    except Exception as e:
        error_msg = str(e)
        logger.warning("Model call error: %s", error_msg)

        # Classify error
        is_recoverable = False
        if "429" in error_msg or "529" in error_msg or "overloaded" in error_msg.lower():
            is_recoverable = True
        elif "prompt_too_long" in error_msg or "413" in error_msg:
            is_recoverable = True  # handled via compact
        elif "max_output_tokens" in error_msg:
            is_recoverable = True  # handled via escalation

        return {
            "last_error": error_msg,
        }


async def compact_check_node(state: AgentState, config: dict[str, Any]) -> dict:
    """Check if auto-compact should trigger before calling the agent.

    This replaces the token estimation + should_auto_compact check
    that happens at the start of each query_loop iteration.
    """
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import should_auto_compact

    messages = state.get("messages", [])
    context_window = state.get("context_window", 200_000)
    compact_consecutive_failures = state.get("compact_consecutive_failures", 0)

    # Estimate tokens
    estimated_tokens = estimate_messages_tokens(
        [m.to_api_dict() if hasattr(m, "to_api_dict") else str(m) for m in messages]
    )

    if should_auto_compact(estimated_tokens, context_window, compact_consecutive_failures):
        logger.info("Auto-compact triggered: estimated %d tokens", estimated_tokens)
        # The route_after_compact_check will send us to the compact node
        return {}

    # No compact needed, proceed to agent
    return {}


async def compact_node(state: AgentState, config: dict[str, Any]) -> dict:
    """Perform context compaction.

    Summarizes old messages and inserts a CompactBoundaryMessage,
    keeping recent turns intact.
    """
    from cc.compact.compact import compact_messages
    from cc.langgraph.adapters import from_internal_messages, to_internal_messages

    messages = state.get("messages", [])

    # Convert to internal message format for compaction
    internal_msgs = to_internal_messages(messages)

    configurable = config.get("configurable", {})
    call_model_fn = configurable.get("call_model_for_compact")

    if call_model_fn is None:
        logger.warning("No call_model function available for compaction")
        return {"compact_consecutive_failures": state.get("compact_consecutive_failures", 0) + 1}

    try:
        compacted = await compact_messages(internal_msgs, call_model_fn)

        if len(compacted) < len(internal_msgs):
            # Convert back to LangChain messages
            new_messages = from_internal_messages(compacted)
            # Extract compact boundary info for state
            boundaries = state.get("compact_boundaries", [])
            for msg in compacted:
                if hasattr(msg, "type") and msg.type == "compact_boundary":
                    boundaries.append({"summary": msg.summary, "position": len(compacted) - 1})

            return {
                "messages": new_messages,
                "compact_consecutive_failures": 0,
                "compact_boundaries": boundaries,
            }
        else:
            return {"compact_consecutive_failures": state.get("compact_consecutive_failures", 0) + 1}
    except Exception as e:
        logger.warning("Auto-compact failed: %s", e)
        return {"compact_consecutive_failures": state.get("compact_consecutive_failures", 0) + 1}


async def error_recovery_node(state: AgentState, config: dict[str, Any]) -> dict:
    """Handle error recovery based on error type.

    Replaces the error recovery logic in query_loop:
    - prompt_too_long (413) -> reactive compact
    - max_output_tokens -> escalate max_tokens
    - 429/529/overloaded -> retry with exponential backoff
    """
    last_error = state.get("last_error")
    if last_error is None:
        return {}

    retry_count = state.get("retry_count", 0)
    max_retry = 5
    current_max_tokens = state.get("current_max_tokens", 16384)
    max_output_recovery_count = state.get("max_output_recovery_count", 0)
    has_attempted_reactive_compact = state.get("has_attempted_reactive_compact", False)

    result: dict[str, Any] = {}

    if "prompt_too_long" in last_error or "413" in last_error:
        # Reactive compact: try once, then give up
        if not has_attempted_reactive_compact:
            result["has_attempted_reactive_compact"] = True
            # Route will go to compact node
            return result
        else:
            # Already attempted, fatal error
            result["last_error"] = f"FATAL: {last_error}"
            return result

    elif "max_output_tokens" in last_error:
        # Escalate max_tokens
        if max_output_recovery_count < 3:
            from cc.core.query_loop import ESCALATED_MAX_TOKENS
            result["current_max_tokens"] = ESCALATED_MAX_TOKENS
            result["max_output_recovery_count"] = max_output_recovery_count + 1
            # Decrement turn_count (retry doesn't consume turn budget)
            result["turn_count"] = state.get("turn_count", 0) - 1
            result["last_error"] = None
            return result
        else:
            result["last_error"] = f"FATAL: max_output_tokens recovery exhausted"
            return result

    elif any(s in last_error for s in ["429", "529", "overloaded"]):
        # Recoverable API error: retry with backoff
        if retry_count < max_retry:
            retry_count += 1
            backoff = min(2.0 * retry_count, 10.0)
            await asyncio.sleep(backoff)
            # Decrement turn_count (retry doesn't consume turn budget)
            result["turn_count"] = state.get("turn_count", 0) - 1
            result["retry_count"] = retry_count
            result["last_error"] = None
            return result
        else:
            result["last_error"] = f"FATAL: max retries ({max_retry}) exceeded"
            return result

    else:
        # Unknown error, mark as fatal
        result["last_error"] = f"FATAL: {last_error}"
        return result


async def memory_extract_node(state: AgentState, config: dict[str, Any]) -> dict:
    """Run memory extraction as a side-effect node.

    This fires the background memory extraction task (same as the original),
    then returns immediately without modifying state.
    """
    from cc.memory.extractor import extract_memories
    from cc.memory.session_memory import get_memory_dir

    configurable = config.get("configurable", {})
    call_model_fn = configurable.get("call_model_for_extraction")
    cwd = configurable.get("cwd", ".")

    if call_model_fn is None:
        return {}

    # Calculate incremental message count
    messages = state.get("messages", [])
    visible = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    incremental_count = len(visible)

    # Fire-and-forget background task
    from cc.langgraph.adapters import to_internal_messages
    internal_msgs = to_internal_messages(messages)

    asyncio.create_task(
        _background_extract(internal_msgs, cwd, call_model_fn, incremental_count)
    )

    return {}  # No state change


async def _background_extract(
    messages: list,
    cwd: str,
    call_model_fn: Any,
    new_message_count: int,
) -> None:
    """Background task for memory extraction."""
    try:
        await extract_memories(
            messages=messages,
            cwd=cwd,
            call_model=call_model_fn,
            new_message_count=new_message_count,
        )
    except Exception as e:
        logging.warning("Background memory extraction failed: %s", e)
