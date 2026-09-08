from __future__ import annotations

from cc.memory.llm_planner import parse_llm_rag_plan, plan_rag_query_async
from cc.memory.planner import plan_rag_query


def test_parse_llm_rag_plan_json() -> None:
    raw = '{"refined_query":"auth bug fix pattern","memory_types":["experience","compact_summary"],"max_hops":2}'
    plan = parse_llm_rag_plan(raw, original_query="fix auth bug", max_hops=2)
    assert plan is not None
    assert plan.original_query == "auth bug fix pattern"
    assert "experience" in plan.memory_types
    assert plan.max_hops == 2


async def test_plan_rag_query_async_falls_back_without_model() -> None:
    plan, source = await plan_rag_query_async("find code test policy", max_hops=2, use_llm=True)
    assert source == "deterministic"
    assert "code" in plan.scopes or plan.memory_types
