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
from cc.langgraph.tools.artifact_read import ArtifactReadTool
from cc.langgraph.tools.tasks import (
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
    get_task_store,
)
from cc.langgraph.tools.ask_user import AskUserQuestionTool
from cc.langgraph.tools.agent import AgentTool
from cc.langgraph.tools.a2a_delegate import A2ADelegateTool
from cc.tools.bash.backend import BashExecutionBackend

__all__ = [
    "BashTool",
    "FileReadTool",
    "FileEditTool",
    "FileWriteTool",
    "GlobTool",
    "GrepTool",
    "WebFetchTool",
    "ArtifactReadTool",
    "TaskCreateTool",
    "TaskGetTool",
    "TaskListTool",
    "TaskUpdateTool",
    "AskUserQuestionTool",
    "AgentTool",
    "A2ADelegateTool",
    "get_task_store",
    "build_tool_list",
]


def build_tool_list(
    cwd: str | None = None,
    call_model_factory: Any = None,
    model: str = "claude-sonnet-4-20250514",
    input_fn: Any = None,
    a2a_known_agents: dict[str, str] | None = None,
    memory_search_enabled: bool = False,
    vector_backend: Any = None,
    embedding_cache: Any = None,
    bash_backend: BashExecutionBackend | None = None,
) -> list:
    """Build the complete list of tools for bind_tools().

    Replaces the old _build_registry() in main.py.
    Returns a list of CCBaseTool instances.

    Args:
        a2a_known_agents: Known remote agent name→URL mapping.
            When non-empty, A2ADelegateTool is registered so the LLM
            can delegate tasks to those agents.
        memory_search_enabled: Register MemorySearchTool when True.
        vector_backend: VectorStorageBackend instance for memory search.
        embedding_cache: EmbeddingCache instance for memory search.
    """
    tools: list[Any] = [
        BashTool(cwd=cwd, backend=bash_backend),
        FileReadTool(workspace_root=cwd),
        FileEditTool(workspace_root=cwd),
        FileWriteTool(workspace_root=cwd),
        GlobTool(),
        GrepTool(),
        WebFetchTool(),
        ArtifactReadTool(),
        TaskCreateTool(),
        TaskGetTool(),
        TaskListTool(),
        TaskUpdateTool(),
        AskUserQuestionTool(input_fn=input_fn),
    ]

    # A2ADelegateTool — only registered when remote agents are configured
    if a2a_known_agents:
        a2a_tool = A2ADelegateTool(known_agents=a2a_known_agents)
        a2a_tool.description = a2a_tool.build_dynamic_description()
        tools.append(a2a_tool)

    # MemorySearchTool — vector-based search over conversation history + memories (replaces ES)
    if memory_search_enabled:
        try:
            from cc.langgraph.tools.memory_search import MemorySearchTool
            if vector_backend and embedding_cache:
                tools.append(MemorySearchTool(
                    vector_backend=vector_backend,
                    embedding_cache=embedding_cache,
                ))
        except Exception:
            pass  # Vector backend unavailable — skip without crashing

    # AgentTool requires call_model_factory for spawning sub-agents
    if call_model_factory is not None:
        tools.append(AgentTool(
            parent_tools=tools,
            call_model_factory=call_model_factory,
            model=model,
        ))

    return tools
