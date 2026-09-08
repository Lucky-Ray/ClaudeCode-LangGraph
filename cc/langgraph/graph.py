"""LangGraph StateGraph construction for the agent runtime."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from cc.langgraph.state import AgentState


def build_agent_graph(
    tools: list[Any],
    hooks: list[Any] | None = None,
    checkpointer: Any | None = None,
    guard_policy: Any | None = None,
    interrupt_manager: Any | None = None,
) -> Any:
    """Build and compile the LangGraph agent runtime.

    Graph structure:
        START -> compact_check -> (conditional)
            -> rag_retrieval -> agent -> (conditional: tools | END)
            -> compact -> agent
        tools -> memory_extract -> compact_check
        error_recovery -> (conditional: agent | compact | END)

    When rag_memory_mode="full", compact_check routes directly to agent
    (skipping rag_retrieval).

    Args:
        tools: List of CCBaseTool instances.
        hooks: Optional list of HookConfig for pre/post tool hooks.
        checkpointer: Optional LangGraph checkpointer for persistence.

    Returns:
        Compiled LangGraph graph ready for invocation.
    """
    from cc.langgraph.nodes import (
        agent_node,
        compact_check_node,
        compact_node,
        error_recovery_node,
        experience_review_node,
        memory_extract_node,
    )
    from cc.audit.integration import with_audit
    from cc.langgraph.rag_retrieval import rag_retrieval_node
    from cc.langgraph.tool_node import CCToolNode
    from cc.langgraph.routing import (
        route_after_agent,
        route_after_compact_check,
        route_after_error_recovery,
        route_after_tools,
    )

    graph = StateGraph(AgentState)

    # Add nodes (wrapped with audit recorder)
    graph.add_node("compact_check", with_audit("compact_check", compact_check_node))
    graph.add_node("compact", with_audit("compact", compact_node))
    graph.add_node("rag_retrieval", with_audit("rag_retrieval", rag_retrieval_node))
    graph.add_node("agent", with_audit("agent", agent_node))
    graph.add_node("error_recovery", with_audit("error_recovery", error_recovery_node))
    graph.add_node("tools", CCToolNode(
        tools=tools,
        hooks=hooks,
        guard_policy=guard_policy,
        interrupt_manager=interrupt_manager,
    ))
    graph.add_node("memory_extract", with_audit("memory_extract", memory_extract_node))
    graph.add_node("experience_review", with_audit("experience_review", experience_review_node))

    # Add edges
    graph.add_edge(START, "compact_check")
    graph.add_conditional_edges("compact_check", route_after_compact_check)
    graph.add_edge("compact", "agent")
    graph.add_edge("rag_retrieval", "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_conditional_edges("error_recovery", route_after_error_recovery)
    graph.add_edge("tools", "memory_extract")
    graph.add_edge("memory_extract", "experience_review")
    graph.add_conditional_edges("experience_review", route_after_tools)

    return graph.compile(checkpointer=checkpointer)
