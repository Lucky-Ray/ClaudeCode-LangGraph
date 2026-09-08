"""Default graph template — wraps build_agent_graph."""

from __future__ import annotations

from typing import Any

from cc.compiler.plan import PlanResourceLimits


class DefaultTemplate:
    """Wrap existing build_agent_graph without modifying it."""

    name = "default"
    description = "通用 7 节点 agent 循环"

    def __init__(self, tools: list[Any] | None = None, hooks: list[Any] | None = None) -> None:
        self._tools = tools or []
        self._hooks = hooks

    def instantiate(self, params: dict[str, Any], limits: PlanResourceLimits) -> Any:
        """Build default agent graph."""
        from cc.langgraph.graph import build_agent_graph

        tools = params.get("tools", self._tools)
        hooks = params.get("hooks", self._hooks)
        guard_policy = params.get("guard_policy")
        return build_agent_graph(tools=tools, hooks=hooks, guard_policy=guard_policy)
