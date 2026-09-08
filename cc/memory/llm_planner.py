"""Optional LLM-assisted RAG query planning (Dify Agentic RAG alignment)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from cc.memory.planner import RagQueryPlan, plan_rag_query

logger = logging.getLogger(__name__)

_ALLOWED_MEMORY_TYPES = frozenset({
    "project", "reference", "compact_summary", "turn", "experience", "memory", "user",
})

RAG_LLM_PLANNER_PROMPT = """\
You are a retrieval planner. Given the recent user task text, decide what memories
to search and how to refine the query.

Return ONLY compact JSON with keys:
- refined_query: string (focused retrieval query)
- memory_types: array of strings from project, reference, compact_summary, turn, experience, memory
- max_hops: integer 1 or 2

Prefer compact_summary and experience when the user asks about prior work, lessons,
or debugging patterns. Prefer reference when docs/policy are mentioned.
"""


def parse_llm_rag_plan(raw_text: str, *, original_query: str, max_hops: int) -> RagQueryPlan | None:
    """Parse LLM JSON output into a validated RagQueryPlan."""
    text = raw_text.strip()
    if not text:
        return None
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    refined_query = str(data.get("refined_query", "") or original_query).strip() or original_query
    memory_types = [
        str(item)
        for item in (data.get("memory_types") or [])
        if str(item) in _ALLOWED_MEMORY_TYPES
    ]
    hop_limit = int(data.get("max_hops", max_hops) or max_hops)
    hop_limit = max(1, min(hop_limit, max(1, max_hops)))

    fallback = plan_rag_query(original_query, max_hops=hop_limit)
    return RagQueryPlan(
        original_query=refined_query,
        scopes=fallback.scopes,
        memory_types=memory_types or fallback.memory_types,
        query_terms=fallback.query_terms,
        max_hops=hop_limit,
    )


async def _collect_model_text(call_model_fn: Callable[..., Any], prompt: str) -> str:
    """Collect text from the project's call_model stream API."""
    from cc.core.events import TextDelta, TurnComplete

    messages = [{"role": "user", "content": prompt}]
    parts: list[str] = []
    async for event in call_model_fn(messages=messages, system=RAG_LLM_PLANNER_PROMPT, tools=None):
        if isinstance(event, TextDelta):
            parts.append(event.text)
        elif isinstance(event, TurnComplete):
            break
    return "".join(parts).strip()


async def plan_rag_query_async(
    query: str,
    *,
    max_hops: int = 2,
    call_model_fn: Callable[..., AsyncIterator[Any]] | None = None,
    use_llm: bool = True,
) -> tuple[RagQueryPlan, str]:
    """Plan retrieval with optional LLM router; always returns a usable plan.

    Returns (plan, planner_source) where planner_source is ``llm`` or ``deterministic``.
    """
    deterministic = plan_rag_query(query, max_hops=max_hops)
    if not use_llm or call_model_fn is None:
        return deterministic, "deterministic"

    try:
        prompt = f"User task:\n{query}\n\nReturn JSON only."
        raw = await _collect_model_text(call_model_fn, prompt)
        parsed = parse_llm_rag_plan(raw, original_query=query, max_hops=max_hops)
        if parsed is not None:
            return parsed, "llm"
    except Exception as exc:
        logger.warning("LLM RAG planner failed, using deterministic fallback: %s", exc)

    return deterministic, "deterministic"
