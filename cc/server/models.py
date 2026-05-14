"""Pydantic request/response schemas for the API layer.

These are API-facing DTOs, independent of the internal data models in cc/models/.
"""

from __future__ import annotations

from pydantic import BaseModel


# ---------- Request models ----------

class QueryRequest(BaseModel):
    """Start a new agent query within a session."""

    session_id: str
    message: str


class ResumeRequest(BaseModel):
    """Resume an interrupted graph (human-in-the-loop)."""

    session_id: str
    answer: str


# ---------- Response models ----------

class SessionInfo(BaseModel):
    """Summary of a conversation session."""

    id: str
    message_count: int = 0


class SessionListResponse(BaseModel):
    """List of available sessions."""

    sessions: list[SessionInfo]


class SessionMessagesResponse(BaseModel):
    """Full messages of a session."""

    session_id: str
    messages: list[dict]  # Serialized message records


class HistoryEntryResponse(BaseModel):
    """Single command history entry."""

    display: str
    timestamp: float
    project: str
    session_id: str


class HistoryListResponse(BaseModel):
    """List of command history entries."""

    entries: list[HistoryEntryResponse]


class InterruptStatus(BaseModel):
    """Whether a session's graph is interrupted (pending human input)."""

    interrupted: bool
    question: str | None = None


# ---------- Configuration ----------

class AppConfigResponse(BaseModel):
    """Current application configuration (read-only fields)."""

    model: str
    api_key_set: bool  # True if API key is configured (never expose the key itself)
    base_url: str | None = None
    max_tokens: int = 16384
    max_turns: int = 50
    cwd: str = ""
    available_models: list[str] = [
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-20250514",
    ]


class UpdateConfigRequest(BaseModel):
    """Update application configuration."""

    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int | None = None
    max_turns: int | None = None
