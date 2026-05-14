"""Shared dependency injection for the FastAPI server."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastapi import Request


@dataclass
class AppState:
    """Application-wide state shared across all request handlers.

    Populated once during app startup, read by every request via Depends().
    Configurable fields can be updated at runtime via POST /api/config.
    """

    graph: Any  # Compiled LangGraph StateGraph
    checkpointer: Any  # JsonlSaver instance
    system_prompt: str  # Pre-built system prompt text
    tools: list[Any]  # CCBaseTool list
    chat_model: Any  # ChatAnthropic instance
    call_model_factory: Any  # Callable[[str, int], ChatAnthropic]
    cwd: str = ""
    model: str = "claude-sonnet-4-20250514"
    api_key: str = ""
    # Runtime-configurable fields
    base_url: str | None = None
    max_tokens: int = 16384
    max_turns: int = 50
    active_runs: dict[str, Any] = field(default_factory=dict)  # session_id -> config


def get_app_state(request: Request) -> AppState:
    """FastAPI dependency that extracts AppState from the app instance."""
    return request.app.state.app_state
