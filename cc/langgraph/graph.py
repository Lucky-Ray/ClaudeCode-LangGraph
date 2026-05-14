"""LangGraph StateGraph construction for the agent runtime."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from cc.langgraph.state import AgentState


def build_agent_graph(
    tools: list[Any],
    hooks: list[Any] | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Build and compile the LangGraph agent runtime.

    Graph structure:
        START -> compact_check -> (conditional)
            -> agent -> (conditional: tools | END)
            -> compact -> agent
        tools -> memory_extract -> compact_check
        error_recovery -> (conditional: agent | compact | END)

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
        memory_extract_node,
    )
    from cc.langgraph.tool_node import CCToolNode
    from cc.langgraph.routing import (
        route_after_agent,
        route_after_compact_check,
        route_after_error_recovery,
        route_after_tools,
    )

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("compact_check", compact_check_node)
    graph.add_node("compact", compact_node)
    graph.add_node("agent", agent_node)
    graph.add_node("error_recovery", error_recovery_node)
    graph.add_node("tools", CCToolNode(tools=tools, hooks=hooks))
    graph.add_node("memory_extract", memory_extract_node)

    # Add edges
    graph.add_edge(START, "compact_check")
    graph.add_conditional_edges("compact_check", route_after_compact_check)
    graph.add_edge("compact", "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_conditional_edges("error_recovery", route_after_error_recovery)
    graph.add_edge("tools", "memory_extract")
    graph.add_conditional_edges("memory_extract", route_after_tools)

    return graph.compile(checkpointer=checkpointer)
