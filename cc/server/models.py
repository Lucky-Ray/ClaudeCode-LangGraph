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
    regenerate: bool = False


class ResumeRequest(BaseModel):
    """Resume an interrupted graph (human-in-the-loop)."""

    session_id: str
    answer: str


# ---------- Response models ----------

class SessionInfo(BaseModel):
    """Summary of a conversation session."""

    id: str
    message_count: int = 0
    title: str | None = None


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
    max_tokens: int = 16384      # Max output tokens per turn
    context_window: int = 200000  # Model's context window size
    max_turns: int = 50
    cwd: str = ""
    tool_artifact_threshold_bytes: int = 200_000
    tool_artifact_dir: str = ""
    bash_backend: str = "local"
    bash_sandbox_allowed_commands: list[str] = []
    bash_sandbox_denied_commands: list[str] = []
    bash_sandbox_max_timeout_ms: int = 120_000
    bash_sandbox_use_temp_workdir: bool = True
    bash_sandbox_inherit_cwd: bool = False
    bash_sandbox_scrub_proxy_env: bool = True
    bash_docker_available: bool | None = None
    bash_docker_error: str | None = None
    bash_docker_image: str = ""
    bash_docker_network: str = ""
    bash_docker_memory: str | None = None
    bash_docker_cpus: str | None = None
    bash_docker_hardened: bool = False
    sandbox_readiness_status: str = "degraded"
    sandbox_readiness_reasons: list[str] = []
    structured_final_output_enabled: bool = True
    final_output_audit_enabled: bool = True
    available_models: list[str] = [
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-20250514",
    ]
    custom_models: list[str] = []


class UpdateConfigRequest(BaseModel):
    """Update application configuration."""

    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int | None = None
    max_turns: int | None = None
    cwd: str | None = None
    add_custom_model: str | None = None


# ---------- WebSocket models ----------

class WsClientMessage(BaseModel):
    """Client → Server WebSocket message."""

    type: str = "prompt"  # "prompt" | "interrupt_response" | "cancel"
    message: str | None = None
    value: str | None = None


class WsServerEvent(BaseModel):
    """Server → Client WebSocket event (JSON frame)."""

    kind: str
    payload: dict = {}
    timestamp: float = 0.0
    metadata: dict | None = None
