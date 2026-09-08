"""Agent card assembly for service discovery.

Pure, dependency-light helper so the ``/.well-known/agent-card.json`` endpoint
can reflect the *actual* runtime surface (registered tools + available skills)
instead of a hard-coded list. Kept separate from the FastAPI wiring so it is
unit-testable without spinning up the server.
"""

from __future__ import annotations

from typing import Any


def build_agent_card(
    cfg: Any,
    tool_names: list[str] | None = None,
    skill_names: list[str] | None = None,
) -> dict[str, Any]:
    """Build the agent-card dict.

    Args:
        cfg: A CCConfig-like object (needs ``.model``).
        tool_names: Names of tools currently registered on the agent.
        skill_names: Names of skills discoverable in the workspace.
    """
    tool_names = sorted(tool_names or [])
    skill_names = sorted(skill_names or [])

    capabilities = {
            "streaming": True,
            "hitl": True,
            "session_persistence": True,
            "tool_execution": True,
            "context_compaction": True,
            "progressive_skills": bool(skill_names),
        }

    # A2A delegation capability — reflect outbound agent collaboration
    if "a2a_delegate" in tool_names:
        capabilities["a2a_delegation"] = True

    return {
        "name": "cc-agent",
        "description": "ClaudeCode agent runtime — tool-use agent with session management",
        "version": "0.1.0",
        "protocol_version": "0.3.0",
        "capabilities": capabilities,
        "default_model": getattr(cfg, "model", ""),
        "transports": ["sse", "rest", "websocket", "a2a"],
        "endpoints": {
            "query": "/api/query/stream",
            "resume": "/api/query/resume",
            "sessions": "/api/sessions",
            "health": "/health",
            "websocket": "/ws",
            "a2a_task": "/.a2a/task",
            "a2a_stream": "/.a2a/task/stream",
        },
        "tools": tool_names,
        "skills": skill_names,
    }


def gather_tool_names(tools: Any) -> list[str]:
    """Best-effort extraction of tool names from a tool collection."""
    names: list[str] = []
    for tool in tools or []:
        name = getattr(tool, "name", None) or getattr(tool, "get_name", None)
        if callable(name):
            try:
                name = name()
            except Exception:
                name = None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def gather_skill_names(cwd: str) -> list[str]:
    """Best-effort discovery of skill names in the workspace."""
    try:
        from cc.skills.progressive import SkillRegistry

        registry = SkillRegistry.from_loader(cwd)
        return [s.name for s in registry.list_all()]
    except Exception:
        return []
