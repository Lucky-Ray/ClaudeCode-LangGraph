"""Application bootstrap — single entry point for subsystem initialization.

Called once at startup (CLI or server) to wire:
- Configuration loading
- Execution context initialization
- Tracing setup (based on config)
- Logging configuration

Each step can be individually disabled via CC_DISABLE_xxx environment variables
(inspired by NS noos BootstrapManager feature flags). This is useful for
testing (disable tracing) or embedded scenarios (disable logging).

Usage:
    from cc.bootstrap import bootstrap

    bootstrap()  # Call before any other cc module usage
    # or with overrides:
    bootstrap(tracing_enabled=True, tracing_exporter="console")

    # Disable specific steps via env vars:
    #   CC_DISABLE_TRACING=1  — skip tracing initialization
    #   CC_DISABLE_LOGGING=1  — skip logging configuration
    #   CC_DISABLE_CONTEXT=1  — skip execution context setup
"""

from __future__ import annotations

import atexit
import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)

_bootstrapped = False

# Bootstrap step registry: (name, init_function, disable_env_var)
# Steps execute in order. Each can be skipped via its env var.
_bootstrap_steps: list[tuple[str, str]] = [
    ("config", "CC_DISABLE_CONFIG"),
    ("guard", "CC_DISABLE_GUARD"),
    ("audit", "CC_DISABLE_AUDIT"),
    ("logging", "CC_DISABLE_LOGGING"),
    ("context", "CC_DISABLE_CONTEXT"),
    ("tracing", "CC_DISABLE_TRACING"),
    ("embedding_queue", "CC_DISABLE_EMBEDDING_QUEUE"),
]

# Step implementations — mapped by name
_step_fns: dict[str, Callable[..., None]] = {}


def _register_step(name: str):
    """Decorator to register a bootstrap step implementation."""
    def decorator(fn: Callable[..., None]) -> Callable[..., None]:
        _step_fns[name] = fn
        return fn
    return decorator


def bootstrap(**overrides: Any) -> None:
    """Initialize all CC subsystems from config.

    Safe to call multiple times — only runs once unless reset.
    Each step can be disabled via CC_DISABLE_xxx env vars.
    """
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True

    # Always load config first (even if CC_DISABLE_CONFIG is set, we need it)
    from cc.config import get_config
    cfg = get_config(**overrides)

    skipped: list[str] = []
    for step_name, disable_var in _bootstrap_steps:
        if os.environ.get(disable_var, "").lower() in ("1", "true", "yes"):
            skipped.append(step_name)
            continue
        fn = _step_fns.get(step_name)
        if fn:
            fn(cfg)

    if skipped:
        logger.debug("CC bootstrap: skipped steps: %s", ", ".join(skipped))
    logger.debug("CC bootstrap complete (model=%s, tracing=%s)", cfg.model, cfg.tracing_enabled)


@_register_step("config")
def _init_config(cfg: Any) -> None:
    """Config is already loaded — this step is a no-op placeholder for ordering."""
    pass


_guard_policy: Any | None = None


def get_guard_policy() -> Any | None:
    """Return the guard policy loaded at bootstrap, or None if disabled."""
    return _guard_policy


@_register_step("guard")
def _init_guard(cfg: Any) -> None:
    """Load guard policy from config when CC_GUARD_POLICY is set."""
    global _guard_policy
    _guard_policy = None
    if not getattr(cfg, "guard_policy", ""):
        return
    try:
        from cc.guard.policy import GuardPolicy, resolve_policy_path

        policy_path = resolve_policy_path(cfg.guard_policy_dir, cfg.guard_policy)
        _guard_policy = GuardPolicy.from_yaml(policy_path)
        logger.debug("Guard policy loaded: %s from %s", cfg.guard_policy, policy_path)
    except Exception as e:
        logger.warning("Failed to load guard policy %s: %s", cfg.guard_policy, e)


@_register_step("audit")
def _init_audit(cfg: Any) -> None:
    """Initialize audit recorder when audit is enabled."""
    from cc.audit.recorder import NullAuditRecorder, create_audit_recorder, set_audit_recorder

    if not getattr(cfg, "audit_enabled", True):
        set_audit_recorder(NullAuditRecorder())
        return
    from uuid import uuid4
    recorder = create_audit_recorder(cfg, execution_id=str(uuid4())[:12])
    set_audit_recorder(recorder)
    logger.debug("Audit recorder initialized: %s", getattr(recorder, "trace", None))


@_register_step("logging")
def _setup_logging(cfg: Any) -> None:
    """Configure structured logging based on config."""
    from cc.logging_config import setup_logging

    # Use JSON in production (when tracing is also enabled), compact otherwise
    log_format = "json" if cfg.tracing_enabled else "compact"
    setup_logging(format=log_format, level="WARNING")


@_register_step("context")
def _setup_context(cfg: Any) -> None:
    """Initialize default execution context from config."""
    from cc.context import ExecutionContext, set_context

    ctx = ExecutionContext(mode="cli", model=cfg.model, user_id=cfg.user_id)
    set_context(ctx)


@_register_step("tracing")
def _setup_tracing(cfg: Any) -> None:
    """Wire tracing exporters, OTel tracer, metrics, and OTLP logging.

    Delegates to setup_observability() which handles all three pillars:
    trace + metric + log. Falls back to legacy custom exporters when
    OTel SDK is not available.
    """
    if not cfg.tracing_enabled:
        return

    # Try unified observability init first (trace + metric + log)
    from cc.tracing.observability import setup_observability

    result = setup_observability(cfg)
    tracer = result.get("tracer")

    # Also set up legacy custom exporters when not using OTel tracer
    if tracer is not None:
        # Register atexit hook to flush OTel TracerProvider on process exit
        def _flush_otel_provider():
            try:
                from opentelemetry import trace, metrics
                tp = trace.get_tracer_provider()
                if hasattr(tp, "force_flush"):
                    tp.force_flush(timeout_millis=5000)
                if hasattr(tp, "shutdown"):
                    tp.shutdown()
                mp = metrics.get_meter_provider()
                if hasattr(mp, "force_flush"):
                    mp.force_flush(timeout_millis=5000)
                if hasattr(mp, "shutdown"):
                    mp.shutdown()
            except Exception:
                pass

        atexit.register(_flush_otel_provider)

    if tracer is None:
        from cc.tracing.span import SpanExporter, configure_tracing

        exporters: list[SpanExporter] = []

        if cfg.tracing_exporter == "console":
            from cc.tracing.exporters import ConsoleExporter
            exporters.append(ConsoleExporter())

        elif cfg.tracing_exporter == "file":
            from cc.tracing.exporters import FileExporter
            trace_file = cfg.tracing_file
            if trace_file is None:
                from pathlib import Path
                trace_file = Path.home() / ".claude" / "traces.jsonl"
            exporters.append(FileExporter(trace_file))

        # Degrade genai/otlp to genai JSONL when OTel SDK absent
        if cfg.tracing_exporter in ("genai", "otlp"):
            from pathlib import Path
            from cc.tracing.exporters import FileExporter
            from cc.tracing.genai import GenAISpanExporter
            trace_file = cfg.tracing_file or (Path.home() / ".claude" / "traces.genai.jsonl")
            exporters.append(GenAISpanExporter(FileExporter(trace_file)))

        if exporters:
            configure_tracing(*exporters)

    # Activate EventBus when tracing is on
    _activate_event_bus()

    logger.info("Tracing enabled: %s", cfg.tracing_exporter)


def _provider_system(provider: str) -> str:
    """Map CC provider name to OTel gen_ai.system value."""
    return {
        "anthropic": "anthropic",
        "openai": "openai",
        "gemini": "gemini",
    }.get(provider, "anthropic")


@_register_step("embedding_queue")
def _init_embedding_queue(cfg: Any) -> None:
    """Initialize the global EmbeddingQueue for batch vector writes.

    Creates EmbeddingCache + ChromaVectorBackend (lightweight fallback)
    by default. When PgVectorBackend or other real backend is configured
    externally (via main.py / server), the queue gets re-wired there.

    CC_DISABLE_EMBEDDING_QUEUE=1 skips this step entirely.
    """
    from cc.storage.embedding_cache import EmbeddingCache
    from cc.storage.embedding_queue import EmbeddingQueue, set_embedding_queue

    # Create cache instance (no embed_fn — will use sentence-transformers lazily)
    cache = EmbeddingCache()

    # Use lightweight ChromaVectorBackend as default (CI-safe, no Docker needed)
    # Real deployments override this with PgVectorBackend/QdrantBackend via main.py
    try:
        from cc.storage.vector_backend import ChromaVectorBackend
        backend = ChromaVectorBackend(collection_name="cc_memory")
    except Exception:
        logger.warning("Could not create default vector backend for EmbeddingQueue")
        return

    queue = EmbeddingQueue(
        embedding_cache=cache,
        vector_backend=backend,
        batch_size=cfg.embed_batch_size,
        batch_timeout_ms=cfg.embed_batch_timeout_ms,
    )
    set_embedding_queue(queue)
    logger.debug("EmbeddingQueue registered (will start on first async loop)")

    # Note: queue.start() must be called in an async context (main.py / server lifespan)
    # Bootstrap is sync, so we defer start to the async entry point.


def _activate_event_bus() -> None:
    """Activate the global EventBus for tracing subscribers."""
    from cc.events.bus import EventBus
    from cc.langgraph.stream_bridge import set_event_bus

    bus = EventBus()
    set_event_bus(bus)
    logger.info("EventBus activated for tracing subscribers")


def reset_bootstrap() -> None:
    """Reset bootstrap state (for testing)."""
    global _bootstrapped, _guard_policy
    _bootstrapped = False
    _guard_policy = None
