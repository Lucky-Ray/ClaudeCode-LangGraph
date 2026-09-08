"""Agent state definition for LangGraph StateGraph."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage


def message_reducer(left: list[BaseMessage], right: list[BaseMessage] | BaseMessage) -> list[BaseMessage]:
    """Custom reducer for messages state field.

    Implements add_messages semantics with support for:
    - Appending new messages
    - Updating existing messages by id
    - Removing messages via RemoveMessage
    """
    from langchain_core.messages import RemoveMessage, merge_message_runs

    if not isinstance(right, list):
        right = [right]

    # Process removals and updates
    result = list(left)
    remove_ids = set()
    new_messages: list[BaseMessage] = []

    for msg in right:
        if isinstance(msg, RemoveMessage):
            remove_ids.add(msg.id)
        else:
            new_messages.append(msg)

    # Filter out removed messages
    result = [m for m in result if m.id not in remove_ids]

    # Update existing or append new
    for msg in new_messages:
        existing_idx = None
        for i, existing in enumerate(result):
            if existing.id == msg.id and msg.id is not None:
                existing_idx = i
                break
        if existing_idx is not None:
            result[existing_idx] = msg
        else:
            result.append(msg)

    # Merge consecutive same-role messages (LangChain compatibility)
    result = merge_message_runs(result)

    return result


class AgentState(TypedDict, total=False):
    """State schema for the Claude Code agent graph.

    Fields with Annotated[list[BaseMessage], message_reducer] use the custom reducer
    for merging messages. Other fields are overwritten on each node return.
    """

    messages: Annotated[list[BaseMessage], message_reducer]
    system_prompt: str
    system_prompt_cacheable: str
    system_prompt_dynamic: str
    prompt_cache_hash: str
    turn_count: int
    max_turns: int
    current_max_tokens: int
    max_output_recovery_count: int
    has_attempted_reactive_compact: bool
    compact_consecutive_failures: int
    retry_count: int
    last_error: str | None
    context_window: int
    compact_boundaries: list[dict[str, Any]]
    rag_context: str          # Batch 35: RAG-retrieved memory text for system prompt
    rag_query: str            # Batch 35: query used for RAG retrieval
    rag_memory_mode: str      # "full" | "rag" | "hybrid" — controls routing to rag_retrieval node
    experience_review_count: int
    experience_retrieval: dict[str, Any]
