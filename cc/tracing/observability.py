"""Unified observability initialization — trace + metric + log three pillars.

Single entry point for bootstrap to call: setup_observability(cfg).
Configures all three pillars based on CCConfig, with graceful
degradation when optional dependencies (opentelemetry-sdk, OTLP)
are not available.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def setup_observability(cfg: Any) -> dict[str, Any]:
    """Initialize trace + metric + log observability from config.

    Returns a dict with initialized components:
      - "tracer": OTel Tracer or None
      - "metrics": metrics dict from setup_meter()
      - "otel_logging": bool (True if OTLP logging bridge active)

    This should be called from cc.bootstrap after config is loaded.
    When tracing_enabled=False, all pillars are noop (zero cost).
    """
    result: dict[str, Any] = {
        "tracer": None,
        "metrics": {},
        "otel_logging": False,
    }

    if not getattr(cfg, "tracing_enabled", False):
        logger.debug("Observability disabled (tracing_enabled=False)")
        return result

    otlp_endpoint = getattr(cfg, "otlp_endpoint", None)

    # 1. Trace — build OTel tracer with gen_ai attributes
    tracer = _setup_trace(cfg)
    result["tracer"] = tracer

    # 2. Metrics — create all instruments with OTLP export
    from cc.tracing.metrics import setup_meter

    metrics = setup_meter(getattr(cfg, "model", "cc-agent"), otlp_endpoint=otlp_endpoint)
    result["metrics"] = metrics

    # 3. Log — bridge to OTLP if exporter supports it
    from cc.tracing.otel_logging import setup_otel_logging

    otel_logging_ok = setup_otel_logging(endpoint=otlp_endpoint)
    result["otel_logging"] = otel_logging_ok

    logger.info(
        "Observability initialized: tracer=%s, metrics=%d instruments, otpl_logging=%s",
        "active" if tracer else "noop",
        len(metrics),
        "active" if otel_logging_ok else "noop",
    )

    return result


def _setup_trace(cfg: Any) -> Any | None:
    """Build and configure the OTel tracer from config."""
    from cc.tracing.genai import build_otel_tracer

    exporter_type = getattr(cfg, "tracing_exporter", "none")
    if exporter_type == "none":
        return None

    # Map config exporter names to build_otel_tracer types
    type_map = {
        "console": "console",
        "file": "console",      # File exporter handled separately via FileExporter
        "genai": "in_memory",
        "otlp": "otlp",
    }
    mapped_type = type_map.get(exporter_type, "none")
    if mapped_type == "none":
        return None

    endpoint = getattr(cfg, "otlp_endpoint", None)
    tracer = build_otel_tracer(
        service_name="cc-agent",
        system=getattr(cfg, "llm_provider", "anthropic"),
        exporter_type=mapped_type,
        endpoint=endpoint,
    )

    # Wire tracer into trace_span system
    if tracer is not None:
        from cc.tracing.span import set_otel_tracer

        set_otel_tracer(tracer)

    return tracer
