"""LangChain BaseTool subclass with concurrency safety support."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool


class CCBaseTool(BaseTool):
    """Base class for all Claude Code tools, extending LangChain's BaseTool.

    Adds the is_concurrency_safe() method which is used by CCToolNode
    to partition tool calls into concurrent-safe and serial batches.
    This is domain-specific logic that LangChain's BaseTool does not have.

    Subclasses should:
    - Set `name`, `description` as class attributes
    - Set `args_schema` to a Pydantic model for input validation
    - Implement `_run()` for sync and `_arun()` for async execution
    - Override `is_concurrency_safe()` if the tool can run concurrently
    """

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        """Whether this tool can run concurrently with others.

        Override in subclasses. Default: False (serial).
        Corresponds to the original Tool.is_concurrency_safe().
        """
        return False


def build_tool_list(
    tools: list[CCBaseTool],
) -> list[CCBaseTool]:
    """Build a flat list of CCBaseTool instances for bind_tools().

    Replaces the old ToolRegistry.get_api_schemas() approach.
    LangChain's bind_tools() accepts a list of BaseTool instances
    and handles schema generation automatically.
    """
    return tools
