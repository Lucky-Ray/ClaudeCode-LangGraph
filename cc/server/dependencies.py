"""Shared dependency injection for the FastAPI server."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from cc.config import get_config


@dataclass
class AppState:
    """Application-wide state shared across all request handlers.

    Populated once during app startup, read by every request via Depends().
    Configurable fields can be updated at runtime via POST /api/config.
    """

    graph: Any  # Compiled LangGraph StateGraph
    checkpointer: Any  # JsonlSaver instance
    system_prompt: str  # Pre-built system prompt text (joined)
    system_prompt_cacheable: str = ""
    system_prompt_dynamic: str = ""
    tools: list[Any]  # CCBaseTool list
    chat_model: Any  # ChatAnthropic instance
    call_model_factory: Any  # Callable[[str, int], ChatAnthropic]
    cwd: str = ""
    model: str = field(default_factory=lambda: get_config().model)
    api_key: str = ""
    # Runtime-configurable fields
    base_url: str | None = None
    max_tokens: int = 16384
    max_turns: int = 50
    active_runs: dict[str, Any] = field(default_factory=dict)  # session_id -> config
    # RAG memory config (passed from cc.config at startup)
    rag_memory_mode: str = "rag"
    rag_memory_k: int = 5
    rag_memory_min_score: float = 0.3
    rag_memory_max_tokens: int = 1500
    rag_query_window: int = 3
    rag_retrieval_strategy: str = "hybrid"
    rag_use_rerank: bool = False
    rag_agentic_plan_enabled: bool = True
    rag_llm_planner_enabled: bool = False
    prompt_upstream_cache_enabled: bool = True
    experience_retrieval_strategy: str = "hybrid"
    heartbeat_enabled: bool = False
    heartbeat_interval_seconds: int = 3600
    user_id: str = ""
    scope_strategy: str = "cwd_only"
    custom_models: list[str] = field(default_factory=list)
    session_recording_mode: str = "off"


def get_app_state(request: Request) -> AppState:
    """FastAPI dependency that extracts AppState from the app instance."""
    return request.app.state.app_state
