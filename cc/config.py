"""Unified configuration for the CC harness system.

Consolidates all environment variable access into a single typed config class.
Supports loading from: environment variables → Claude Code settings.json → .env file → defaults.

This also reads ~/.claude/settings.json (written by CCswitch and similar plugins)
so that model/provider changes made via the plugin automatically propagate to this
project without manually editing .env.

Usage:
    from cc.config import get_config

    cfg = get_config()
    print(cfg.model)          # "claude-sonnet-4-20250514"
    print(cfg.max_tokens)     # 16384
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def _strip_model_annotation(model: str) -> str:
    """Remove display annotations like [1M], [1M] from model IDs.

    Some model selectors (CCswitch, /model) append context-window annotations
    (e.g. "claude-qwen3.7-max[1M]") which are meant for display but get
    written into settings.json. API gateways reject these as invalid model IDs.
    """
    import re
    return re.sub(r'\[.*?\]', '', model).strip()


# Model → context window size mapping (tokens)
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "claude-opus-4": 200_000,
    "claude-opus-4-7": 200_000,
    "claude-opus-4-20250514": 200_000,
    "claude-sonnet-4": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-sonnet-4-20250514": 200_000,
    "claude-haiku-4": 200_000,
    "claude-haiku-4-5": 200_000,
    "claude-haiku-4-5-20251001": 200_000,
}


def get_context_window(model: str) -> int:
    """Get the context window size for a model.

    Matches by prefix so "claude-opus-4-7" → 200K, "claude-sonnet-4-20250514" → 200K.
    Falls back to 200_000 (Claude default) for unknown models.
    """
    for key, size in MODEL_CONTEXT_WINDOWS.items():
        if model.startswith(key) or key.startswith(model):
            return size
    # Unknown model — default to 200K (most Claude models)
    return 200_000


def _load_claude_settings_env(key: str) -> str | None:
    """Read an env key from ~/.claude/settings.json (CCswitch plugin config).

    CCswitch writes env vars and the selected model into settings.json.
    By reading it here, the project auto-syncs when CCswitch changes the model.
    """
    try:
        home = Path.home()
    except RuntimeError:
        # Fallback when Path.home() fails (e.g. some CI environments)
        home = Path(os.environ.get("USERPROFILE", os.environ.get("HOME", ".")))
    settings_path = home / ".claude" / "settings.json"
    if not settings_path.is_file():
        return None
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    # settings.json has an "env" dict with env-var-style keys
    env_dict = data.get("env", {})

    # For ANTHROPIC_MODEL, the top-level "model" key (set by CCswitch) takes
    # priority over env.ANTHROPIC_MODEL (which stores the default sonnet name).
    if key == "ANTHROPIC_MODEL" and "model" in data:
        return _strip_model_annotation(str(data["model"]))

    value = env_dict.get(key)
    if value is not None:
        return str(value)

    return None


def _load_dotenv_value(key: str) -> str | None:
    """Try to read a key from .env file in project root."""
    env_file = Path.cwd() / ".env"
    if not env_file.is_file():
        # Also try package root
        env_file = Path(__file__).parent.parent / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip("\"'")
    return None


def _env(key: str, default: str | None = None) -> str | None:
    """Get value: env vars > Claude settings.json > .env file > default."""
    return (
        os.environ.get(key)
        or _load_claude_settings_env(key)
        or _load_dotenv_value(key)
        or default
    )


def _csv_env(key: str, default: str = "") -> list[str]:
    raw = _env(key, default) or ""
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_gateway_models() -> list[str]:
    """Read available model IDs from ~/.claude/cache/gateway-models.json.

    This file is written by CCswitch and the Claude Code gateway model
    discovery feature. It contains all models available on the configured
    gateway endpoint.
    """
    cache_path = Path.home() / ".claude" / "cache" / "gateway-models.json"
    if not cache_path.is_file():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    models = data.get("models", [])
    return [m.get("id", "") for m in models if m.get("id")]


@dataclass(frozen=True)
class CCConfig:
    """Harness configuration — immutable after creation."""

    # --- API ---
    api_key: str = ""
    base_url: str | None = None
    model: str = "claude-sonnet-4-20250514"
    fallback_model: str | None = None
    max_tokens: int = 16384
    max_turns: int = 50
    llm_provider: Literal["anthropic", "openai", "gemini"] = "anthropic"

    # --- Resilience ---
    max_retries: int = 3
    rate_limit_qpm: int | None = None

    # --- Tools ---
    tool_result_max_chars: int = 50_000
    tool_result_truncation_mode: Literal["truncate", "head_tail"] = "head_tail"
    tool_artifact_threshold_bytes: int = 200_000
    tool_artifact_dir: str = ""
    tools_allowlist: list[str] = field(default_factory=list)
    tools_denylist: list[str] = field(default_factory=list)
    tools_require_approval: list[str] = field(default_factory=list)
    bash_backend: Literal["local", "restricted", "docker"] = "local"
    bash_sandbox_allowed_commands: list[str] = field(default_factory=list)
    bash_sandbox_denied_commands: list[str] = field(default_factory=lambda: [
        "rm",
        "rmdir",
        "del",
        "erase",
        "format",
        "shutdown",
        "reboot",
    ])
    bash_sandbox_max_timeout_ms: int = 120_000
    bash_sandbox_use_temp_workdir: bool = True
    bash_sandbox_inherit_cwd: bool = False
    bash_sandbox_scrub_proxy_env: bool = True
    bash_docker_image: str = "python:3.12-slim"
    bash_docker_network: str = "none"
    bash_docker_memory: str | None = None
    bash_docker_cpus: str | None = None

    # --- Skills ---
    progressive_skills: bool = False

    # --- Session ---
    session_backend: Literal["jsonl", "memory", "redis", "sql"] = "jsonl"
    sessions_dir: Path | None = None
    redis_url: str = "redis://localhost:6379/0"
    sql_url: str = "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory"
    compaction_enabled: bool = False
    compaction_strategy: Literal[
        "token_threshold", "message_count", "keep_last_n", "summary_plus_last_n"
    ] = "token_threshold"
    compaction_max_tokens: int = 150_000
    compaction_max_messages: int = 50
    compaction_keep_recent: int = 4
    compaction_check_interval: int = 1
    compaction_overlap: int = 0

    # --- Tracing ---
    tracing_enabled: bool = False
    tracing_exporter: Literal["console", "file", "genai", "otlp", "none"] = "none"
    tracing_file: Path | None = None
    otlp_endpoint: str | None = None

    # --- A2A (inter-agent delegation) ---
    a2a_enabled: bool = False
    a2a_known_agents: dict[str, str] = field(default_factory=dict)  # name → URL

    # --- RAG (vector search) ---
    rag_enabled: bool = False
    rag_k: int = 5
    rag_scope: str | None = None

    # --- Prompt Cache (L1 Redis) ---
    prompt_cache_enabled: bool = True
    prompt_cache_static_ttl: int = 1800
    prompt_cache_semistatic_ttl: int = 600

    # --- Memory Search (replaces ES History Search, Batch 31) ---
    memory_search_enabled: bool = False

    # --- Multi-user isolation (Batch 32) ---
    user_id: str = ""
    scope_strategy: Literal["cwd_only", "user_cwd", "global"] = "cwd_only"

    # --- Embedding Queue (Batch 36) ---
    embed_batch_size: int = 10
    embed_batch_timeout_ms: int = 500

    # --- Hot Messages Cache (Batch 34) ---
    hot_messages_enabled: bool = True
    hot_messages_window: int = 6
    hot_messages_ttl: int = 86400

    # --- RAG Memory (Batch 35) ---
    rag_memory_mode: Literal["full", "rag", "hybrid"] = "rag"
    rag_memory_k: int = 5
    rag_memory_min_score: float = 0.3
    rag_memory_max_tokens: int = 1500
    rag_query_window: int = 3
    rag_retrieval_strategy: Literal["vector", "keyword", "hybrid"] = "hybrid"
    rag_max_hops: int = 2
    rag_evidence_max_tokens: int = 1500

    # --- Cross-encoder Reranking (Batch 40) ---
    rag_use_rerank: bool = False
    rag_agentic_plan_enabled: bool = True
    rag_llm_planner_enabled: bool = False

    # --- Prompt upstream cache (OpenClaw / Hermes) ---
    prompt_upstream_cache_enabled: bool = True

    # --- Experience retrieval ---
    experience_retrieval_strategy: Literal["keyword", "hybrid", "vector"] = "hybrid"

    # --- Heartbeat / cron (OpenClaw) ---
    heartbeat_enabled: bool = False
    heartbeat_interval_seconds: int = 3600

    # --- Vector Backend (Batch 41) ---
    vector_backend: Literal["pgvector", "chroma", "qdrant", "milvus"] = "pgvector"
    qdrant_url: str = "http://localhost:6333"
    milvus_url: str = "http://localhost:19530"

    # --- Tool Result Cache (Batch 42) ---
    tool_cache_enabled: bool = True
    tool_cache_ttl: int = 300

    # --- User Profile Cache (Batch 38) ---
    user_profile_cache_enabled: bool = True

    # --- Memory Decay (Batch 39) ---
    memory_decay_enabled: bool = True
    memory_decay_half_life_user: int = 90
    memory_decay_half_life_project: int = 30
    memory_decay_half_life_reference: int = 180
    memory_stale_after: int = 365

    # --- Server ---
    server_host: str = "127.0.0.1"
    server_port: int = 8000

    # --- Observability (Batch 43) ---
    metrics_enabled: bool = True
    metrics_exporter: Literal["otlp", "prometheus", "off"] = "off"
    session_recording_mode: Literal["off", "input_only", "input_output"] = "off"

    # --- Guard Policy (Batch 44) ---
    guard_policy: str = ""
    guard_policy_dir: str = "cc/guard/policies"

    # --- Audit Trace (Batch 45) ---
    audit_enabled: bool = True
    audit_storage: Literal["jsonl", "sql"] = "jsonl"
    structured_final_output_enabled: bool = True
    final_output_audit_enabled: bool = True

    # --- Plan Compiler (Batch 46) ---
    plan_template_dir: str = "cc/compiler/templates"
    plan_dir: str = "plans"

    # --- Paths ---
    cwd: str = field(default_factory=lambda: str(Path.cwd()))


def load_config(**overrides: object) -> CCConfig:
    """Load configuration from environment variables with optional overrides.

    Priority: explicit overrides > env vars > .env file > defaults.
    """
    api_key = _env("ANTHROPIC_API_KEY") or _env("ANTHROPIC_AUTH_TOKEN") or ""
    base_url = _env("ANTHROPIC_BASE_URL")
    model = _strip_model_annotation(_env("ANTHROPIC_MODEL", "claude-sonnet-4-20250514") or "claude-sonnet-4-20250514")
    fallback_model = _strip_model_annotation(_env("ANTHROPIC_FALLBACK_MODEL") or "") or None
    max_tokens = int(_env("CC_MAX_TOKENS", "16384") or "16384")
    max_turns = int(_env("CC_MAX_TURNS", "50") or "50")
    llm_provider = _env("CC_LLM_PROVIDER", "anthropic") or "anthropic"
    max_retries = int(_env("CC_MAX_RETRIES", "3") or "3")
    rate_limit_qpm_str = _env("CC_RATE_LIMIT_QPM")
    rate_limit_qpm = int(rate_limit_qpm_str) if rate_limit_qpm_str else None

    # Tracing
    tracing_enabled = _env("CC_TRACING", "0") in ("1", "true", "yes")
    tracing_exporter = _env("CC_TRACING_EXPORTER", "none") or "none"
    tracing_file_str = _env("CC_TRACING_FILE")
    tracing_file = Path(tracing_file_str) if tracing_file_str else None
    otlp_endpoint = _env("CC_OTLP_ENDPOINT") or _env("OTEL_EXPORTER_OTLP_ENDPOINT")

    # Session
    compaction_enabled = _env("CC_COMPACTION", "0") in ("1", "true", "yes")
    compaction_strategy = _env("CC_COMPACTION_STRATEGY", "token_threshold") or "token_threshold"
    compaction_check_interval = int(_env("CC_COMPACTION_CHECK_INTERVAL", "1") or "1")
    compaction_overlap = int(_env("CC_COMPACTION_OVERLAP", "0") or "0")
    session_backend = _env("CC_SESSION_BACKEND", "jsonl") or "jsonl"
    redis_url = _env("CC_REDIS_URL", "redis://localhost:6379/0") or "redis://localhost:6379/0"
    sql_url = _env("CC_SQL_URL", "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory") or "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory"

    # Skills
    progressive_skills = _env("CC_PROGRESSIVE_SKILLS", "0") in ("1", "true", "yes")

    # Tools permissions
    tools_allowlist_raw = _env("CC_TOOLS_ALLOWLIST", "") or ""
    tools_allowlist = [t.strip() for t in tools_allowlist_raw.split(",") if t.strip()]
    tools_denylist_raw = _env("CC_TOOLS_DENYLIST", "") or ""
    tools_denylist = [t.strip() for t in tools_denylist_raw.split(",") if t.strip()]
    tools_require_approval_raw = _env("CC_TOOLS_REQUIRE_APPROVAL", "") or ""
    tools_require_approval = [t.strip() for t in tools_require_approval_raw.split(",") if t.strip()]
    tool_artifact_threshold_bytes = int(_env("CC_TOOL_ARTIFACT_THRESHOLD_BYTES", "200000") or "200000")
    tool_artifact_dir = _env("CC_TOOL_ARTIFACT_DIR", "~/.cc/artifacts") or "~/.cc/artifacts"
    bash_backend = _env("CC_BASH_BACKEND", "local") or "local"
    bash_sandbox_allowed_commands = _csv_env("CC_BASH_SANDBOX_ALLOWED_COMMANDS")
    bash_sandbox_denied_commands = _csv_env(
        "CC_BASH_SANDBOX_DENIED_COMMANDS",
        "rm,rmdir,del,erase,format,shutdown,reboot",
    )
    bash_sandbox_max_timeout_ms = int(_env("CC_BASH_SANDBOX_MAX_TIMEOUT_MS", "120000") or "120000")
    bash_sandbox_use_temp_workdir = _env("CC_BASH_SANDBOX_TEMP_WORKDIR", "1") not in ("0", "false", "no")
    bash_sandbox_inherit_cwd = _env("CC_BASH_SANDBOX_INHERIT_CWD", "0") in ("1", "true", "yes")
    bash_sandbox_scrub_proxy_env = _env("CC_BASH_SANDBOX_SCRUB_PROXY_ENV", "1") not in ("0", "false", "no")
    bash_docker_image = _env("CC_BASH_DOCKER_IMAGE", "python:3.12-slim") or "python:3.12-slim"
    bash_docker_network = _env("CC_BASH_DOCKER_NETWORK", "none") or "none"
    bash_docker_memory = _env("CC_BASH_DOCKER_MEMORY") or None
    bash_docker_cpus = _env("CC_BASH_DOCKER_CPUS") or None

    # A2A inter-agent delegation
    a2a_enabled = _env("CC_A2A_ENABLED", "0") in ("1", "true", "yes")
    a2a_enabled = _env("CC_A2A_ENABLED", "0") in ("1", "true", "yes")
    a2a_agents_raw = _env("CC_A2A_AGENTS", "") or ""
    a2a_known_agents: dict[str, str] = {}
    if a2a_agents_raw:
        try:
            a2a_known_agents = json.loads(a2a_agents_raw)
        except json.JSONDecodeError:
            # Fallback: comma-separated "name:url,name:url"
            for pair in a2a_agents_raw.split(","):
                pair = pair.strip()
                if ":" in pair and "/" in pair:
                    # Split on first colon that's part of URL (after name:)
                    name_part, url_part = pair.split(":", 1)
                    # url_part may still be incomplete (e.g. "http//host:port")
                    # so try splitting on last colon for name:host:port format
                    if pair.count(":") >= 2:
                        # "name:http://host:8001" → split on first colon
                        name_part = pair.split(":", 1)[0].strip()
                        url_part = pair.split(":", 1)[1].strip()
                    a2a_known_agents[name_part.strip()] = url_part.strip()
    # Enable A2A if known agents are configured even without explicit flag
    if a2a_known_agents:
        a2a_enabled = True

    # Server
    server_host = _env("CC_HOST", "127.0.0.1") or "127.0.0.1"
    server_port = int(_env("CC_PORT", "8000") or "8000")

    # RAG
    rag_enabled = _env("CC_RAG_ENABLED", "0") in ("1", "true", "yes")
    rag_k = int(_env("CC_RAG_K", "5") or "5")
    rag_scope = _env("CC_RAG_SCOPE") or None

    # Prompt Cache (L1 Redis)
    prompt_cache_enabled = _env("CC_PROMPT_CACHE_ENABLED", "1") not in ("0", "false", "no")
    prompt_cache_static_ttl = int(_env("CC_PROMPT_CACHE_STATIC_TTL", "1800") or "1800")
    prompt_cache_semistatic_ttl = int(_env("CC_PROMPT_CACHE_SEMISTATIC_TTL", "600") or "600")

    # Memory Search (replaces ES History Search)
    memory_search_enabled = _env("CC_MEMORY_SEARCH_ENABLED", "0") in ("1", "true", "yes")

    # Multi-user isolation (Batch 32)
    user_id = _env("CC_USER_ID", "") or ""
    scope_strategy = _env("CC_SCOPE_STRATEGY", "cwd_only") or "cwd_only"

    # Embedding Queue (Batch 36)
    embed_batch_size = int(_env("CC_EMBED_BATCH_SIZE", "10") or "10")
    embed_batch_timeout_ms = int(_env("CC_EMBED_BATCH_TIMEOUT_MS", "500") or "500")

    # Hot Messages Cache (Batch 34)
    hot_messages_enabled = _env("CC_HOT_MESSAGES_ENABLED", "1") not in ("0", "false", "no")
    hot_messages_window = int(_env("CC_HOT_MESSAGES_WINDOW", "6") or "6")
    hot_messages_ttl = int(_env("CC_HOT_MESSAGES_TTL", "86400") or "86400")

    # RAG Memory (Batch 35)
    rag_memory_mode = _env("CC_RAG_MEMORY_MODE", "rag") or "rag"
    rag_memory_k = int(_env("CC_RAG_MEMORY_K", "5") or "5")
    rag_memory_min_score = float(_env("CC_RAG_MEMORY_MIN_SCORE", "0.3") or "0.3")
    rag_memory_max_tokens = int(_env("CC_RAG_MEMORY_MAX_TOKENS", "1500") or "1500")
    rag_query_window = int(_env("CC_RAG_QUERY_WINDOW", "3") or "3")
    rag_retrieval_strategy = _env("CC_RAG_RETRIEVAL_STRATEGY", "hybrid") or "hybrid"
    rag_max_hops = int(_env("CC_RAG_MAX_HOPS", "2") or "2")
    rag_evidence_max_tokens = int(_env("CC_RAG_EVIDENCE_MAX_TOKENS", str(rag_memory_max_tokens)) or str(rag_memory_max_tokens))

    # Cross-encoder Reranking (Batch 40)
    rag_use_rerank = _env("CC_RAG_USE_RERANK", "0") in ("1", "true", "yes")
    rag_agentic_plan_enabled = _env("CC_RAG_AGENTIC_PLAN_ENABLED", "1") not in ("0", "false", "no")
    rag_llm_planner_enabled = _env("CC_RAG_LLM_PLANNER_ENABLED", "0") in ("1", "true", "yes")
    prompt_upstream_cache_enabled = _env("CC_PROMPT_UPSTREAM_CACHE_ENABLED", "1") not in ("0", "false", "no")
    experience_retrieval_strategy = _env("CC_EXPERIENCE_RETRIEVAL_STRATEGY", "hybrid") or "hybrid"
    if experience_retrieval_strategy not in {"keyword", "hybrid", "vector"}:
        experience_retrieval_strategy = "hybrid"
    heartbeat_enabled = _env("CC_HEARTBEAT_ENABLED", "0") in ("1", "true", "yes")
    heartbeat_interval_seconds = int(_env("CC_HEARTBEAT_INTERVAL_SECONDS", "3600") or "3600")

    # Vector Backend (Batch 41)
    vector_backend = _env("CC_VECTOR_BACKEND", "pgvector") or "pgvector"
    qdrant_url = _env("CC_QDRANT_URL", "http://localhost:6333") or "http://localhost:6333"
    milvus_url = _env("CC_MILVUS_URL", "http://localhost:19530") or "http://localhost:19530"

    # Tool Result Cache (Batch 42)
    tool_cache_enabled = _env("CC_TOOL_CACHE_ENABLED", "1") not in ("0", "false", "no")
    tool_cache_ttl = int(_env("CC_TOOL_CACHE_TTL", "300") or "300")

    # User Profile Cache (Batch 38)
    user_profile_cache_enabled = _env("CC_USER_PROFILE_CACHE_ENABLED", "1") not in ("0", "false", "no")

    # Memory Decay (Batch 39)
    memory_decay_enabled = _env("CC_MEMORY_DECAY_ENABLED", "1") not in ("0", "false", "no")
    memory_decay_half_life_user = int(_env("CC_MEMORY_DECAY_HALF_LIFE_USER", "90") or "90")
    memory_decay_half_life_project = int(_env("CC_MEMORY_DECAY_HALF_LIFE_PROJECT", "30") or "30")
    memory_decay_half_life_reference = int(_env("CC_MEMORY_DECAY_HALF_LIFE_REFERENCE", "180") or "180")
    memory_stale_after = int(_env("CC_MEMORY_STALE_AFTER", "365") or "365")

    # Paths — cwd from env override (set by --cwd CLI option) or Path.cwd()
    cwd_override = _env("CC_CWD")

    # Observability (Batch 43)
    metrics_enabled = _env("CC_METRICS_ENABLED", "1") not in ("0", "false", "no")
    metrics_exporter = _env("CC_METRICS_EXPORTER", "off") or "off"
    session_recording_mode = _env("CC_SESSION_RECORDING_MODE", "off") or "off"

    # Guard Policy (Batch 44)
    guard_policy = _env("CC_GUARD_POLICY", "") or ""
    guard_policy_dir = _env("CC_GUARD_POLICY_DIR", "cc/guard/policies") or "cc/guard/policies"

    # Audit Trace (Batch 45)
    audit_enabled = _env("CC_AUDIT_ENABLED", "1") not in ("0", "false", "no")
    audit_storage = _env("CC_AUDIT_STORAGE", "jsonl") or "jsonl"
    structured_final_output_enabled = _env("CC_STRUCTURED_FINAL_OUTPUT", "1") not in ("0", "false", "no")
    final_output_audit_enabled = _env("CC_FINAL_OUTPUT_AUDIT_ENABLED", "1") not in ("0", "false", "no")

    # Plan Compiler (Batch 46)
    plan_template_dir = _env("CC_PLAN_TEMPLATE_DIR", "cc/compiler/templates") or "cc/compiler/templates"
    plan_dir = _env("CC_PLAN_DIR", "plans") or "plans"

    kwargs: dict[str, object] = {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "fallback_model": fallback_model,
        "llm_provider": llm_provider,
        "max_tokens": max_tokens,
        "max_turns": max_turns,
        "max_retries": max_retries,
        "rate_limit_qpm": rate_limit_qpm,
        "tracing_enabled": tracing_enabled,
        "tracing_exporter": tracing_exporter,
        "tracing_file": tracing_file,
        "otlp_endpoint": otlp_endpoint,
        "compaction_enabled": compaction_enabled,
        "compaction_strategy": compaction_strategy,
        "compaction_check_interval": compaction_check_interval,
        "compaction_overlap": compaction_overlap,
        "session_backend": session_backend,
        "redis_url": redis_url,
        "sql_url": sql_url,
        "progressive_skills": progressive_skills,
        "tools_allowlist": tools_allowlist,
        "tools_denylist": tools_denylist,
        "tools_require_approval": tools_require_approval,
        "tool_artifact_threshold_bytes": tool_artifact_threshold_bytes,
        "tool_artifact_dir": tool_artifact_dir,
        "bash_backend": bash_backend,
        "bash_sandbox_allowed_commands": bash_sandbox_allowed_commands,
        "bash_sandbox_denied_commands": bash_sandbox_denied_commands,
        "bash_sandbox_max_timeout_ms": bash_sandbox_max_timeout_ms,
        "bash_sandbox_use_temp_workdir": bash_sandbox_use_temp_workdir,
        "bash_sandbox_inherit_cwd": bash_sandbox_inherit_cwd,
        "bash_sandbox_scrub_proxy_env": bash_sandbox_scrub_proxy_env,
        "bash_docker_image": bash_docker_image,
        "bash_docker_network": bash_docker_network,
        "bash_docker_memory": bash_docker_memory,
        "bash_docker_cpus": bash_docker_cpus,
        "server_host": server_host,
        "server_port": server_port,
        "a2a_enabled": a2a_enabled,
        "a2a_known_agents": a2a_known_agents,
        "rag_enabled": rag_enabled,
        "rag_k": rag_k,
        "rag_scope": rag_scope,
        "prompt_cache_enabled": prompt_cache_enabled,
        "prompt_cache_static_ttl": prompt_cache_static_ttl,
        "prompt_cache_semistatic_ttl": prompt_cache_semistatic_ttl,
        "memory_search_enabled": memory_search_enabled,
        "user_id": user_id,
        "scope_strategy": scope_strategy,
        "embed_batch_size": embed_batch_size,
        "embed_batch_timeout_ms": embed_batch_timeout_ms,
        "hot_messages_enabled": hot_messages_enabled,
        "hot_messages_window": hot_messages_window,
        "hot_messages_ttl": hot_messages_ttl,
        "rag_memory_mode": rag_memory_mode,
        "rag_memory_k": rag_memory_k,
        "rag_memory_min_score": rag_memory_min_score,
        "rag_memory_max_tokens": rag_memory_max_tokens,
        "rag_query_window": rag_query_window,
        "rag_retrieval_strategy": rag_retrieval_strategy,
        "rag_max_hops": rag_max_hops,
        "rag_evidence_max_tokens": rag_evidence_max_tokens,
        "rag_use_rerank": rag_use_rerank,
        "rag_agentic_plan_enabled": rag_agentic_plan_enabled,
        "rag_llm_planner_enabled": rag_llm_planner_enabled,
        "prompt_upstream_cache_enabled": prompt_upstream_cache_enabled,
        "experience_retrieval_strategy": experience_retrieval_strategy,
        "heartbeat_enabled": heartbeat_enabled,
        "heartbeat_interval_seconds": heartbeat_interval_seconds,
        "vector_backend": vector_backend,
        "qdrant_url": qdrant_url,
        "milvus_url": milvus_url,
        "tool_cache_enabled": tool_cache_enabled,
        "tool_cache_ttl": tool_cache_ttl,
        "user_profile_cache_enabled": user_profile_cache_enabled,
        "memory_decay_enabled": memory_decay_enabled,
        "memory_decay_half_life_user": memory_decay_half_life_user,
        "memory_decay_half_life_project": memory_decay_half_life_project,
        "memory_decay_half_life_reference": memory_decay_half_life_reference,
        "memory_stale_after": memory_stale_after,
        "cwd": cwd_override or str(Path.cwd()),
        "metrics_enabled": metrics_enabled,
        "metrics_exporter": metrics_exporter,
        "session_recording_mode": session_recording_mode,
        "guard_policy": guard_policy,
        "guard_policy_dir": guard_policy_dir,
        "audit_enabled": audit_enabled,
        "audit_storage": audit_storage,
        "structured_final_output_enabled": structured_final_output_enabled,
        "final_output_audit_enabled": final_output_audit_enabled,
        "plan_template_dir": plan_template_dir,
        "plan_dir": plan_dir,
    }
    # Apply explicit overrides (removes None values from env that shouldn't override)
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return CCConfig(**kwargs)  # type: ignore[arg-type]


# Module-level singleton (lazy)
_config: CCConfig | None = None


def get_config(**overrides: object) -> CCConfig:
    """Get or create the global config singleton."""
    global _config
    if _config is None or overrides:
        _config = load_config(**overrides)
    return _config


def reset_config() -> None:
    """Reset the global config (useful in tests)."""
    global _config
    _config = None
