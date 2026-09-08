"""Session management wrapper for the web server.

Wraps cc.session.storage functions and provides helper methods to build
LangGraph config and initial state, matching the pattern from
_run_repl_langgraph() in cc/main.py.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import HumanMessage

from cc.langgraph.adapters import to_lc_messages
from cc.models.messages import Message
from cc.session.history import HistoryEntry, add_to_history
from cc.session.storage import list_sessions, load_session, save_session

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages session CRUD and LangGraph config construction."""

    def __init__(self, app_state: Any) -> None:
        self.app_state = app_state

    @property
    def _cwd(self) -> str | None:
        return getattr(self.app_state, "cwd", None) or None

    @property
    def _scope_strategy(self) -> str:
        return getattr(self.app_state, "scope_strategy", "cwd_only")

    def list_sessions(self) -> list[str]:
        """List all session IDs (newest first)."""
        return list_sessions(cwd=self._cwd, scope_strategy=self._scope_strategy)

    def get_session(self, session_id: str) -> list[Message] | None:
        """Load a session's messages."""
        return load_session(session_id, cwd=self._cwd, scope_strategy=self._scope_strategy)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session's JSONL file. Returns True if deleted."""
        from pathlib import Path

        from cc.session.storage import get_sessions_dir, _build_backend

        backend = _build_backend(cwd=self._cwd, scope_strategy=self._scope_strategy)
        path = backend._sessions_dir / f"{session_id}.jsonl"
        if path.exists():
            path.unlink()
            return True
        return False

    def save_session(self, session_id: str, messages: list[Message]) -> None:
        """Save a session's messages."""
        save_session(session_id, messages, cwd=self._cwd, scope_strategy=self._scope_strategy)

    def build_config(self, session_id: str, *, fresh: bool = True) -> dict[str, Any]:
        """Build the LangGraph config dict for a session.

        Args:
            fresh: If True, use a unique thread_id to avoid merging with
                stale checkpointer state from a previous query. If False
                (for resume), use the session_id as thread_id so the
                checkpointer can find the interrupted state.
        """
        import time

        thread_id = f"{session_id}_{time.monotonic_ns()}" if fresh else session_id
        max_turns = getattr(self.app_state, "max_turns", 50)
        return {
            "recursion_limit": max_turns * 5 + 20,
            "configurable": {
                "thread_id": thread_id,
                "chat_model": self.app_state.chat_model,
                "tools": self.app_state.tools,
                "cwd": self.app_state.cwd,
                "call_model_for_compact": self.app_state.call_model_factory(max_tokens=4096),
                "call_model_for_extraction": self.app_state.call_model_factory(max_tokens=1024),
                "call_model_for_rag_plan": self.app_state.call_model_factory(max_tokens=1024),
                "rag_memory_mode": getattr(self.app_state, "rag_memory_mode", "rag"),
                "rag_memory_k": getattr(self.app_state, "rag_memory_k", 5),
                "rag_memory_min_score": getattr(self.app_state, "rag_memory_min_score", 0.3),
                "rag_memory_max_tokens": getattr(self.app_state, "rag_memory_max_tokens", 1500),
                "rag_query_window": getattr(self.app_state, "rag_query_window", 3),
                "rag_retrieval_strategy": getattr(self.app_state, "rag_retrieval_strategy", "hybrid"),
                "rag_use_rerank": getattr(self.app_state, "rag_use_rerank", False),
                "rag_max_hops": getattr(self.app_state, "rag_max_hops", 2),
                "rag_agentic_plan_enabled": getattr(self.app_state, "rag_agentic_plan_enabled", True),
                "rag_llm_planner_enabled": getattr(self.app_state, "rag_llm_planner_enabled", False),
                "prompt_upstream_cache_enabled": getattr(self.app_state, "prompt_upstream_cache_enabled", True),
                "experience_retrieval_strategy": getattr(self.app_state, "experience_retrieval_strategy", "hybrid"),
                "user_id": getattr(self.app_state, "user_id", ""),
            },
        }

    def build_initial_state(
        self, session_id: str, user_message: str, *, regenerate: bool = False,
    ) -> dict[str, Any]:
        """Build initial graph state for a new query.

        If the session has prior messages, they are loaded and converted
        to LangChain format so the graph can continue the conversation.

        When regenerate=True, the last assistant message is removed from
        the loaded history and no new HumanMessage is appended (the last
        user message already exists in the history).
        """
        from langchain_core.messages import AIMessage

        lc_messages: list[Any] = []
        existing = load_session(session_id)
        if existing:
            lc_messages = to_lc_messages(existing)

        if regenerate:
            # Remove the last assistant message so the model regenerates
            while lc_messages and isinstance(lc_messages[-1], AIMessage):
                lc_messages.pop()
            # Also persist the trimmed history to JSONL so reload is clean
            if lc_messages:
                from cc.langgraph.adapters import from_lc_messages
                trimmed_internal = from_lc_messages(lc_messages)
                save_session(session_id, trimmed_internal)
        else:
            lc_messages.append(HumanMessage(content=user_message))

        return {
            "messages": lc_messages,
            "system_prompt": self.app_state.system_prompt,
            "system_prompt_cacheable": getattr(self.app_state, "system_prompt_cacheable", ""),
            "system_prompt_dynamic": getattr(self.app_state, "system_prompt_dynamic", ""),
            "turn_count": 0,
            "max_turns": getattr(self.app_state, "max_turns", 50),
            "current_max_tokens": getattr(self.app_state, "max_tokens", 16384),
            "max_output_recovery_count": 0,
            "has_attempted_reactive_compact": False,
            "compact_consecutive_failures": 0,
            "retry_count": 0,
            "last_error": None,
            "context_window": 200_000,
            "compact_boundaries": [],
            "rag_context": "",
            "rag_query": "",
            "rag_memory_mode": getattr(self.app_state, "rag_memory_mode", "rag"),
        }

    def record_history(self, session_id: str, user_input: str) -> None:
        """Record a user input in the command history."""
        add_to_history(HistoryEntry(
            display=user_input[:200],
            timestamp=time.time(),
            project=self.app_state.cwd,
            session_id=session_id,
        ))
