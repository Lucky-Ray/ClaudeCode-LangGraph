"""Tool registration and builder for the LangGraph agent runtime."""

from __future__ import annotations

from typing import Any

from cc.langgraph.tools.bash import BashTool
from cc.langgraph.tools.file_read import FileReadTool
from cc.langgraph.tools.file_edit import FileEditTool
from cc.langgraph.tools.file_write import FileWriteTool
from cc.langgraph.tools.glob import GlobTool
from cc.langgraph.tools.grep import GrepTool
from cc.langgraph.tools.web_fetch import WebFetchTool
from cc.langgraph.tools.tasks import (
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
    get_task_store,
)
from cc.langgraph.tools.ask_user import AskUserQuestionTool
from cc.langgraph.tools.agent import AgentTool

__all__ = [
    "BashTool",
    "FileReadTool",
    "FileEditTool",
    "FileWriteTool",
    "GlobTool",
    "GrepTool",
    "WebFetchTool",
    "TaskCreateTool",
    "TaskGetTool",
    "TaskListTool",
    "TaskUpdateTool",
    "AskUserQuestionTool",
    "AgentTool",
    "get_task_store",
    "build_tool_list",
]


def build_tool_list(
    cwd: str | None = None,
    call_model_factory: Any = None,
    model: str = "claude-sonnet-4-20250514",
    input_fn: Any = None,
) -> list:
    """Build the complete list of tools for bind_tools().

    Replaces the old _build_registry() in main.py.
    Returns a list of CCBaseTool instances.
    """
    tools: list[Any] = [
        BashTool(cwd=cwd),
        FileReadTool(),
        FileEditTool(),
        FileWriteTool(),
        GlobTool(),
        GrepTool(),
        WebFetchTool(),
        TaskCreateTool(),
        TaskGetTool(),
        TaskListTool(),
        TaskUpdateTool(),
        AskUserQuestionTool(input_fn=input_fn),
    ]

    # AgentTool requires call_model_factory for spawning sub-agents
    if call_model_factory is not None:
        tools.append(AgentTool(
            parent_tools=tools,
            call_model_factory=call_model_factory,
            model=model,
        ))

    return tools
