"""RAG retrieval node — LangGraph node that retrieves relevant memories per turn.

Inserted between compact_check and agent in the StateGraph flow.
When rag_memory_mode != "rag", the node is routed around (skipped).

Per-turn flow:
1. Collect recent user messages (last rag_query_window messages)
2. Concatenate them as query text
3. Call MemoryRetriever.retrieve() → top-K memories
4. Format as rag_context string → write to state["rag_context"]
5. Agent node reads rag_context and injects into system prompt dynamic layer
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

logger = logging.getLogger(__name__)


def format_rag_context(memories: list[Any]) -> str:
    """Format retrieved memories as system prompt injection text.

    Returns empty string if no memories retrieved (no injection).
    """
    if not memories:
        return ""

    lines = ["## Relevant memories\n"]
    lines.append(
        "The following memories and conversation snippets were retrieved as "
        "relevant to your current task. Use them as context, but verify "
        "before acting on specific claims.\n"
    )

    for m in memories:
        # Label by type
        type_label = {
            "project": "project",
            "reference": "reference",
            "compact_summary": "past conversation",
            "turn": "conversation turn",
            "memory": "stored memory",
            "experience": "experience lesson",
        }.get(m.type, m.type)

        # Truncate long content for prompt
        content = m.content
        if len(content) > 300:
            content = content[:300] + "..."

        lines.append(f"### {type_label}: {m.scope} (score: {m.score:.2f})")
        lines.append(content)
        lines.append("")  # blank line separator

    return "\n".join(lines)


async def rag_retrieval_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """LangGraph node: retrieve relevant memories and write to state.

    This node runs before the agent node, so retrieved memories are
    available for the agent's system prompt assembly.
    """
    configurable = config.get("configurable", {})

    # Validate experiment controls outside the retrieval fallback. Invalid
    # experiment configuration must fail fast instead of silently degrading.
    experience_mode = configurable.get("experience_injection_mode", "all")
    if experience_mode not in {"off", "all", "subset"}:
        raise ValueError(f"Unsupported experience_injection_mode: {experience_mode}")
    injected_ids = set(configurable.get("experience_injected_ids", []))
    if experience_mode == "subset" and not injected_ids:
        raise ValueError("experience_injected_ids is required for subset mode")

    # Skip if not in RAG mode
    rag_mode = configurable.get("rag_memory_mode", "full")
    if rag_mode == "full":
        return {}  # No retrieval in full mode — all memories injected directly

    # Collect query from recent user messages
    messages = state.get("messages", [])
    query_window = config.get("configurable", {}).get("rag_query_window", 3)

    query_parts = []
    for msg in reversed(messages):
        # Get text content from user messages
        if hasattr(msg, "content") and isinstance(msg.content, str):
            query_parts.append(msg.content)
        elif hasattr(msg, "type") and msg.type == "human":
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                query_parts.append(content)
        if len(query_parts) >= query_window:
            break

    if not query_parts:
        return {"rag_context": "", "rag_query": ""}

    query = " ".join(query_parts)

    # Get scope from config/context
    cwd = config.get("configurable", {}).get("cwd", "")
    user_id = config.get("configurable", {}).get("user_id", "")
    from cc.memory.scope import build_scope

    scope = build_scope(user_id, cwd)
    from cc.self_improve.experience import ExperienceStore

    if experience_mode == "subset":
        available_ids = {
            lesson.lesson_id
            for lesson in await ExperienceStore().list_lessons(scope=scope, limit=10_000)
        }
        missing_ids = injected_ids - available_ids
        if missing_ids:
            raise ValueError(f"Unknown experience lesson ids in scope: {sorted(missing_ids)}")

    # Retrieve memories — use configured vector backend (pgvector by default)
    from cc.memory.retrieval import MemoryRetriever
    from cc.storage.embedding_cache import EmbeddingCache

    try:
        from cc.config import get_config
        _cfg = get_config()
        from cc.storage import create_vector_backend
        vector_backend = create_vector_backend(_cfg)
        strategy = config.get("configurable", {}).get("rag_retrieval_strategy", "hybrid")
        retriever = MemoryRetriever(
            vector_backend=vector_backend,
            embedding_cache=EmbeddingCache(),
            strategy=strategy,
        )
        agentic_enabled = bool(config.get("configurable", {}).get("rag_agentic_plan_enabled", True))
        max_hops = int(config.get("configurable", {}).get("rag_max_hops", 2) or 2)
        default_types = ["project", "reference", "compact_summary", "turn", "experience"]
        from cc.memory.llm_planner import plan_rag_query_async
        from cc.memory.retrieval import multi_hop_retrieve

        llm_planner_enabled = bool(config.get("configurable", {}).get("rag_llm_planner_enabled", False))
        call_model_fn = config.get("configurable", {}).get("call_model_for_rag_plan")
        if agentic_enabled:
            plan, planner_source = await plan_rag_query_async(
                query,
                max_hops=max_hops,
                call_model_fn=call_model_fn,
                use_llm=llm_planner_enabled,
            )
        else:
            from cc.memory.planner import plan_rag_query
            plan = plan_rag_query(query, max_hops=1)
            planner_source = "deterministic"
        memory_types = (plan.memory_types if plan and plan.memory_types else default_types)
        if experience_mode != "all":
            # Baseline/subset arms must not receive experience records through
            # the generic vector-memory path.
            memory_types = [memory_type for memory_type in memory_types if memory_type != "experience"]
        retrieval_query = plan.original_query if plan else query
        memories, rag_hops = await multi_hop_retrieve(
            retriever,
            retrieval_query,
            scope,
            top_k=config.get("configurable", {}).get("rag_memory_k", 5),
            max_hops=max_hops if agentic_enabled else 1,
            max_tokens=config.get("configurable", {}).get("rag_memory_max_tokens", 1500),
            min_score=config.get("configurable", {}).get("rag_memory_min_score", 0.3),
            types=memory_types,
            strategy=strategy,
            plan=plan,
        )
        from cc.self_improve.experience import format_experience_context

        experience_strategy = config.get("configurable", {}).get(
            "experience_retrieval_strategy",
            getattr(_cfg, "experience_retrieval_strategy", "hybrid"),
        )
        experience_memories = []
        if experience_mode != "off":
            experience_memories = await ExperienceStore().retrieve(
                query=query,
                scope=scope,
                top_k=max(
                    config.get("configurable", {}).get("experience_memory_k", 3),
                    len(injected_ids),
                ),
                min_score=(
                    0.0
                    if experience_mode == "subset"
                    else config.get("configurable", {}).get("experience_memory_min_score", 0.2)
                ),
                record_usage=not bool(config.get("configurable", {}).get("eval_read_only", False)),
                strategy=str(experience_strategy),
                embedding_cache=EmbeddingCache(),
                lesson_ids=injected_ids if experience_mode == "subset" else None,
            )
        rag_context = format_rag_context(memories)
        experience_context = format_experience_context(experience_memories)
        if experience_context:
            rag_context = "\n\n".join(part for part in (rag_context, experience_context) if part)
        experience_hits = [
            {
                "lesson_id": memory.id,
                "score": round(memory.score, 4),
                "trigger": memory.metadata.get("trigger", ""),
                "confidence": memory.metadata.get("confidence", 0.0),
            }
            for memory in experience_memories
        ]
    except Exception as exc:
        logger.warning("RAG retrieval failed, degrading to empty context: %s", exc)
        rag_context = ""
        experience_hits = []
        rag_hops = []
        plan = None
        planner_source = "deterministic"

    rag_plan = plan.to_dict() if plan is not None else None
    return {
        "rag_context": rag_context,
        "rag_query": query,
        "experience_retrieval": {
            "query": query,
            "enabled": experience_mode != "off",
            "mode": experience_mode,
            "requested_lesson_ids": sorted(injected_ids),
            "hit_count": len(experience_hits),
            "lessons": experience_hits,
        },
        "rag_plan": rag_plan,
        "rag_hops": rag_hops,
        "rag_planner_source": planner_source,
    }
