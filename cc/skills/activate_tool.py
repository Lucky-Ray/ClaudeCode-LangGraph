"""ActivateSkillTool — LLM-driven progressive skill disclosure.

Wraps a :class:`~cc.skills.progressive.SkillRegistry` and exposes an
``activate_skill`` tool. Skill bodies are kept out of the system prompt; the
model calls this tool with a skill name to fetch the full instructions on
demand. This implements the progressive disclosure pattern borrowed from NS.
"""

from __future__ import annotations

from typing import Any

from cc.skills.progressive import SkillRegistry, build_activate_skill_schema
from cc.tools.base import Tool, ToolResult, ToolSchema


class ActivateSkillTool(Tool):
    """Tool that returns a skill's full content by name (on demand)."""

    def __init__(self, registry: SkillRegistry) -> None:
        self._registry = registry

    def get_name(self) -> str:
        return "activate_skill"

    def get_schema(self) -> ToolSchema:
        schema = build_activate_skill_schema()
        return ToolSchema(
            name=schema["name"],
            description=schema["description"],
            input_schema=schema["input_schema"],
        )

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        name = str(tool_input.get("skill_name", "")).strip()
        if not name:
            return ToolResult(content="Error: 'skill_name' is required.", is_error=True)

        meta = self._registry.get(name)
        if meta is None:
            available = ", ".join(s.name for s in self._registry.list_all()) or "(none)"
            return ToolResult(
                content=f"Skill '{name}' not found. Available skills: {available}",
                is_error=True,
            )

        content = meta.activate()
        header = f"# Skill: {meta.name}"
        if meta.description:
            header += f"\n{meta.description}"
        return ToolResult(content=f"{header}\n\n{content}")

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True
