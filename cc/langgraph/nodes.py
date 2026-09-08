"""Node functions for the LangGraph agent runtime."""

from __future__ import annotations

import asyncio
import hashlib
import logging

from cc.memory.extractor import extract_memories
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from cc.langgraph.state import AgentState

logger = logging.getLogger(__name__)


def _cwd_key(cwd: str) -> str:
    """Short deterministic key from cwd for ES project_hash."""
    return hashlib.sha256(cwd.encode()).hexdigest()[:16]


async def agent_node(state: AgentState, config: RunnableConfig) -> dict:
    """Call the LLM with current messages and tools bound.

    This replaces the core of query_loop's "call model" phase.
    The ChatAnthropic model is passed via config["configurable"].
    """
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import should_auto_compact
    from cc.tracing import trace_span
    from cc.tracing.semconv import SPAN_AGENT, ATTR_TURN_COUNT, ATTR_MAX_TURNS, ATTR_RAG_CONTEXT_PRESENT

    configurable = config.get("configurable", {})
    chat_model = configurable.get("chat_model")
    system_prompt = state.get("system_prompt", "")
    cacheable = state.get("system_prompt_cacheable", "")
    dynamic_base = state.get("system_prompt_dynamic", "")
    rag_context = state.get("rag_context", "")
    dynamic_prompt = dynamic_base or system_prompt
    if rag_context:
        dynamic_prompt = "\n\n".join(part for part in (dynamic_prompt, rag_context) if part)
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
    api_msgs = []
    for m in messages:
        if hasattr(m, "to_api_dict"):
            api_msgs.append(m.to_api_dict())
        elif hasattr(m, "content"):
            api_msgs.append({"role": getattr(m, "type", "unknown"), "content": m.content if isinstance(m.content, str) else str(m.content)})
        else:
            api_msgs.append({"role": "unknown", "content": str(m)})
    estimated_tokens = estimate_messages_tokens(api_msgs)

    # Auto-compact is handled by the compact_check node, not here

    # Build messages for the model
    from cc.langgraph.adapters import prepare_model_messages
    model_messages = prepare_model_messages(
        messages,
        system_prompt,
        system_prompt_cacheable=cacheable,
        system_prompt_dynamic=dynamic_prompt,
        enable_upstream_cache=config.get("configurable", {}).get("prompt_upstream_cache_enabled", True),
    )

    # Call the model — use ainvoke for clean final response.
    # Streaming events are captured by LangGraph's astream_events at the graph level
    # when the model itself supports streaming (ChatAnthropic streams internally).
    async with trace_span(
        SPAN_AGENT,
        model=getattr(chat_model, "model", "") if chat_model else "",
        turn_count=turn_count,
        max_turns=max_turns,
        estimated_tokens=estimated_tokens,
        rag_context_present=bool(rag_context),
    ) as span:
        try:
            tools = configurable.get("tools", [])
            bound = chat_model.bind_tools(tools) if tools else chat_model

            response = await bound.ainvoke(
                model_messages,
                config={"max_tokens": current_max_tokens},
            )

            # Normalize content: Fireworks returns list[dict] but AIMessage.content should be str
            # for clean serialization in session storage.
            if isinstance(response.content, list):
                text_parts = []
                for block in response.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                if text_parts:
                    response.content = " ".join(text_parts)

            # Record metrics
            tool_calls_count = len(response.tool_calls) if hasattr(response, "tool_calls") and response.tool_calls else 0
            span.set_attribute("tool_calls_count", tool_calls_count)
            span.set_attribute("stop_reason", getattr(response, "stop_reason", ""))

            from cc.tracing.metrics import record_llm_request, record_session_turn
            model_name = getattr(chat_model, "model", "") if chat_model else ""
            record_llm_request(model=model_name)
            record_session_turn()

            return {
                "messages": [response],
                "turn_count": turn_count + 1,
                "last_error": None,
            }
        except Exception as e:
            error_msg = str(e)
            logger.warning("Model call error: %s", error_msg)

            span.set_attribute("error", True)
            span.set_attribute("error.message", error_msg)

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


async def compact_check_node(state: AgentState, config: RunnableConfig) -> dict:
    """Check if auto-compact should trigger before calling the agent.

    This replaces the token estimation + should_auto_compact check
    that happens at the start of each query_loop iteration.
    """
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import should_auto_compact
    from cc.tracing import trace_span
    from cc.tracing.semconv import SPAN_COMPACT_CHECK, ATTR_ESTIMATED_TOKENS, ATTR_CONTEXT_WINDOW

    messages = state.get("messages", [])
    context_window = state.get("context_window", 200_000)
    compact_consecutive_failures = state.get("compact_consecutive_failures", 0)

    # Estimate tokens — convert BaseMessage objects to text for estimation
    api_msgs = []
    for m in messages:
        if hasattr(m, "to_api_dict"):
            api_msgs.append(m.to_api_dict())
        elif hasattr(m, "content"):
            api_msgs.append({"role": getattr(m, "type", "unknown"), "content": m.content if isinstance(m.content, str) else str(m.content)})
        else:
            api_msgs.append({"role": "unknown", "content": str(m)})
    estimated_tokens = estimate_messages_tokens(api_msgs)

    async with trace_span(
        SPAN_COMPACT_CHECK,
        estimated_tokens=estimated_tokens,
        context_window=context_window,
        compact_consecutive_failures=compact_consecutive_failures,
    ) as span:
        need_compact = should_auto_compact(estimated_tokens, context_window, compact_consecutive_failures)
        span.set_attribute("need_compact", need_compact)

    if need_compact:
        logger.info("Auto-compact triggered: estimated %d tokens", estimated_tokens)
        # The route_after_compact_check will send us to the compact node
        return {}

    # No compact needed, proceed to agent
    return {}


async def compact_node(state: AgentState, config: RunnableConfig) -> dict:
    """Perform context compaction.

    Summarizes old messages and inserts a CompactBoundaryMessage,
    keeping recent turns intact.
    """
    from cc.compact.compact import compact_messages
    from cc.langgraph.adapters import from_internal_messages, to_internal_messages
    from cc.tracing import trace_span
    from cc.tracing.semconv import SPAN_COMPACT
    from cc.tracing.metrics import record_compact_duration

    messages = state.get("messages", [])

    # Convert to internal message format for compaction
    internal_msgs = to_internal_messages(messages)

    configurable = config.get("configurable", {})
    call_model_fn = configurable.get("call_model_for_compact")
    cwd = configurable.get("cwd", ".")

    if call_model_fn is None:
        logger.warning("No call_model function available for compaction")
        return {"compact_consecutive_failures": state.get("compact_consecutive_failures", 0) + 1}

    async with trace_span(
        SPAN_COMPACT,
        before_messages=len(messages),
        compact_consecutive_failures=state.get("compact_consecutive_failures", 0),
    ) as span:
        try:
            from cc.api.token_estimation import estimate_messages_tokens
            from cc.compact.compact import compression_made_progress

            before_api_msgs = []
            for m in messages:
                if hasattr(m, "to_api_dict"):
                    before_api_msgs.append(m.to_api_dict())
                elif hasattr(m, "content"):
                    before_api_msgs.append({
                        "role": getattr(m, "type", "unknown"),
                        "content": m.content if isinstance(m.content, str) else str(m.content),
                    })
                else:
                    before_api_msgs.append({"role": "unknown", "content": str(m)})
            before_tokens = estimate_messages_tokens(before_api_msgs)

            compacted = await compact_messages(internal_msgs, call_model_fn)

            after_api_msgs = []
            compacted_lc = from_internal_messages(compacted)
            for m in compacted_lc:
                if hasattr(m, "content"):
                    after_api_msgs.append({
                        "role": getattr(m, "type", "unknown"),
                        "content": m.content if isinstance(m.content, str) else str(m.content),
                    })
            after_tokens = estimate_messages_tokens(after_api_msgs)
            made_progress = compression_made_progress(
                len(internal_msgs),
                len(compacted),
                before_tokens,
                after_tokens,
            )
            span.set_attribute("compact.before_tokens", before_tokens)
            span.set_attribute("compact.after_tokens", after_tokens)
            span.set_attribute("compact.made_progress", made_progress)

            if made_progress:
                new_messages = compacted_lc
                # Extract compact boundary info for state
                boundaries = state.get("compact_boundaries", [])
                for msg in compacted:
                    if hasattr(msg, "type") and msg.type == "compact_boundary":
                        boundaries.append({"summary": msg.summary, "position": len(compacted) - 1})

                        # Evaluation runs may compact in memory but must not
                        # mutate the shared vector store.
                        if configurable.get("eval_read_only", False):
                            continue

                        # Index compact summary to vector storage (replaces ES)
                        try:
                            from cc.memory.conversation_index import ConversationIndexer
                            from cc.storage.embedding_cache import EmbeddingCache
                            from cc.config import get_config as _get_cfg
                            from cc.storage import create_vector_backend
                            _vb = create_vector_backend(_get_cfg())
                            indexer = ConversationIndexer(
                                vector_backend=_vb,
                                embedding_cache=EmbeddingCache(),
                            )
                            session_id = config.get("configurable", {}).get("thread_id", "")
                            await indexer.index_summary(
                                session_id=session_id,
                                summary=msg.summary,
                                scope=f"/{_cwd_key(cwd)}",
                            )
                        except Exception:
                            pass  # Indexing must not crash compact

                span.set_attribute("after_messages", len(new_messages))
                record_compact_duration(span.duration_ms / 1000.0)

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


async def error_recovery_node(state: AgentState, config: RunnableConfig) -> dict:
    """Handle error recovery based on error type.

    Replaces the error recovery logic in query_loop:
    - prompt_too_long (413) -> reactive compact
    - max_output_tokens -> escalate max_tokens
    - 429/529/overloaded -> retry with exponential backoff
    """
    from cc.tracing import trace_span
    from cc.tracing.semconv import SPAN_ERROR_RECOVERY, ERROR_TYPE_429, ERROR_TYPE_413, ERROR_TYPE_529, ERROR_TYPE_MAX_OUTPUT, ERROR_TYPE_UNKNOWN, ACTION_COMPACT, ACTION_BACKOFF, ACTION_ESCALATE, ACTION_FATAL
    from cc.tracing.metrics import record_error

    last_error = state.get("last_error")
    if last_error is None:
        return {}

    retry_count = state.get("retry_count", 0)
    max_retry = 5
    current_max_tokens = state.get("current_max_tokens", 16384)
    max_output_recovery_count = state.get("max_output_recovery_count", 0)
    has_attempted_reactive_compact = state.get("has_attempted_reactive_compact", False)

    # Classify error type for observability
    error_type = ERROR_TYPE_UNKNOWN
    recovery_action = ACTION_FATAL
    if "prompt_too_long" in last_error or "413" in last_error:
        error_type = ERROR_TYPE_413
    elif "max_output_tokens" in last_error:
        error_type = ERROR_TYPE_MAX_OUTPUT
    elif any(s in last_error for s in ["429", "529", "overloaded"]):
        if "429" in last_error:
            error_type = ERROR_TYPE_429
        else:
            error_type = ERROR_TYPE_529

    async with trace_span(
        SPAN_ERROR_RECOVERY,
        error_type=error_type,
        retry_count=retry_count,
        last_error=last_error[:200],
    ) as span:
        record_error(error_type)

        result: dict[str, Any] = {}

        if "prompt_too_long" in last_error or "413" in last_error:
            # Reactive compact: try once, then give up
            if not has_attempted_reactive_compact:
                result["has_attempted_reactive_compact"] = True
                span.set_attribute("recovery_action", "compact")
                return result
            else:
                # Already attempted, fatal error
                result["last_error"] = f"FATAL: {last_error}"
                span.set_attribute("recovery_action", "fatal")
                return result

        elif "max_output_tokens" in last_error:
            # Escalate max_tokens
            if max_output_recovery_count < 3:
                from cc.core.query_loop import ESCALATED_MAX_TOKENS
                result["current_max_tokens"] = ESCALATED_MAX_TOKENS
                result["max_output_recovery_count"] = max_output_recovery_count + 1
                result["turn_count"] = state.get("turn_count", 0) - 1
                result["last_error"] = None
                span.set_attribute("recovery_action", "escalate")
                return result
            else:
                result["last_error"] = f"FATAL: max_output_tokens recovery exhausted"
                span.set_attribute("recovery_action", "fatal")
                return result

        elif any(s in last_error for s in ["429", "529", "overloaded"]):
            # Recoverable API error: retry with backoff
            if retry_count < max_retry:
                retry_count += 1
                backoff = min(2.0 * retry_count, 10.0)
                await asyncio.sleep(backoff)
                result["turn_count"] = state.get("turn_count", 0) - 1
                result["retry_count"] = retry_count
                result["last_error"] = None
                span.set_attribute("recovery_action", "backoff")
                return result
            else:
                result["last_error"] = f"FATAL: max retries ({max_retry}) exceeded"
                span.set_attribute("recovery_action", "fatal")
                return result

        else:
            # Unknown error, mark as fatal
            result["last_error"] = f"FATAL: {last_error}"
            span.set_attribute("recovery_action", "fatal")
            return result


async def memory_extract_node(state: AgentState, config: RunnableConfig) -> dict:
    """Run memory extraction as a side-effect node.

    This fires the background memory extraction task (same as the original),
    then returns immediately without modifying state.
    """
    from cc.memory.session_memory import get_memory_dir
    from cc.tracing import trace_span
    from cc.tracing.semconv import SPAN_MEMORY_EXTRACT

    configurable = config.get("configurable", {})
    if configurable.get("eval_read_only", False):
        return {}
    call_model_fn = configurable.get("call_model_for_extraction")
    cwd = configurable.get("cwd", ".")

    if call_model_fn is None:
        return {}

    # Calculate incremental message count
    messages = state.get("messages", [])
    visible = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    incremental_count = len(visible)

    async with trace_span(
        SPAN_MEMORY_EXTRACT,
        incremental_count=incremental_count,
    ) as span:
        # Fire-and-forget background task
        from cc.langgraph.adapters import to_internal_messages
        internal_msgs = to_internal_messages(messages)

        asyncio.create_task(
            _background_extract(internal_msgs, cwd, call_model_fn, incremental_count)
        )

        # Index user/assistant turns to vector storage (replaces ES)
    # Only index the most recent turns (those added since last extraction)
    session_id = configurable.get("thread_id", "")
    try:
        from cc.memory.conversation_index import ConversationIndexer
        from cc.storage.embedding_cache import EmbeddingCache
        from cc.config import get_config as _get_cfg2
        from cc.storage import create_vector_backend
        indexer = ConversationIndexer(
            vector_backend=create_vector_backend(_get_cfg2()),
            embedding_cache=EmbeddingCache(),
        )
        await _index_recent_turns_vector(indexer, messages, session_id, cwd, incremental_count)
    except Exception:
        pass  # Indexing must not crash the node

    return {}  # No state change


async def experience_review_node(state: AgentState, config: RunnableConfig) -> dict:
    """Reflect on recent messages and persist reusable experience lessons."""
    configurable = config.get("configurable", {})
    if configurable.get("eval_read_only", False):
        return {"experience_review_count": state.get("experience_review_count", 0)}
    cwd = configurable.get("cwd", ".")
    user_id = configurable.get("user_id", "")
    run_id = configurable.get("thread_id", "")
    messages = state.get("messages", [])
    visible = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    if len(visible) < 2:
        return {}

    from cc.memory.scope import build_scope
    from cc.self_improve.experience import (
        build_experience_review_prompt,
        persist_reflection_signals,
        reflection_signals_from_messages,
    )
    from cc.tracing import trace_span

    scope = build_scope(user_id, cwd)
    signals = reflection_signals_from_messages(
        visible,
        scope=scope,
        run_id=run_id,
        max_signals=3,
    )
    if not signals:
        return {"experience_review_count": state.get("experience_review_count", 0)}
    review_prompt = build_experience_review_prompt()

    async with trace_span("experience.review", signal_count=len(signals)) as span:
        async def _persist() -> None:
            try:
                await persist_reflection_signals(signals)
            except Exception as exc:
                logging.warning("Background experience review failed: %s", exc)

        asyncio.create_task(_persist())
        span.set_attribute("experience.signal_count", len(signals))
        span.set_attribute("experience.write_origin", "background_review")
        span.set_attribute("experience.review_prompt_hash", str(hash(review_prompt)))

    return {
        "experience_review_count": state.get("experience_review_count", 0) + len(signals),
    }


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


async def _index_recent_turns_vector(
    indexer: Any,
    messages: list[BaseMessage],
    session_id: str,
    cwd: str,
    incremental_count: int,
) -> None:
    """Index the most recent user/assistant turns to vector storage.

    Only indexes the last N messages (where N = incremental_count) to avoid
    re-indexing the entire history on every turn.
    """
    # Take the last 2*incremental_count messages (user + assistant pairs)
    start_idx = max(0, len(messages) - 2 * incremental_count)
    recent = messages[start_idx:]
    scope = f"/{_cwd_key(cwd)}"

    for turn_index, msg in enumerate(recent):
        role = None
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"

        if role is None:
            continue

        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if not content.strip():
            continue

        # For assistant messages, collect tool names if present
        tools_used: list[str] = []
        if isinstance(msg, AIMessage) and msg.tool_calls:
            tools_used = [tc.get("name", "") for tc in msg.tool_calls if tc.get("name")]

        await indexer.index_turn(
            session_id=session_id,
            turn_index=turn_index,
            role=role,
            content=content[:5000],
            scope=scope,
            tools_used=tools_used,
        )
