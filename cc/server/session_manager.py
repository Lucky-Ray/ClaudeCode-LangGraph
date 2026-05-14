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

    def list_sessions(self) -> list[str]:
        """List all session IDs (newest first)."""
        return list_sessions()

    def get_session(self, session_id: str) -> list[Message] | None:
        """Load a session's messages."""
        return load_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session's JSONL file. Returns True if deleted."""
        from pathlib import Path

        from cc.session.storage import get_sessions_dir

        path = get_sessions_dir() / f"{session_id}.jsonl"
        if path.exists():
            path.unlink()
            return True
        return False

    def save_session(self, session_id: str, messages: list[Message]) -> None:
        """Save a session's messages."""
        save_session(session_id, messages)

    def build_config(self, session_id: str) -> dict[str, Any]:
        """Build the LangGraph config dict for a session."""
        return {
            "configurable": {
                "thread_id": session_id,
                "chat_model": self.app_state.chat_model,
                "tools": self.app_state.tools,
                "cwd": self.app_state.cwd,
                "call_model_for_compact": self.app_state.call_model_factory(max_tokens=4096),
                "call_model_for_extraction": self.app_state.call_model_factory(max_tokens=1024),
            },
        }

    def build_initial_state(self, session_id: str, user_message: str) -> dict[str, Any]:
        """Build initial graph state for a new query.

        If the session has prior messages, they are loaded and converted
        to LangChain format so the graph can continue the conversation.
        """
        lc_messages: list[Any] = []
        existing = load_session(session_id)
        if existing:
            lc_messages = to_lc_messages(existing)
        lc_messages.append(HumanMessage(content=user_message))

        return {
            "messages": lc_messages,
            "system_prompt": self.app_state.system_prompt,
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
        }

    def record_history(self, session_id: str, user_input: str) -> None:
        """Record a user input in the command history."""
        add_to_history(HistoryEntry(
            display=user_input[:200],
            timestamp=time.time(),
            project=self.app_state.cwd,
            session_id=session_id,
        ))
