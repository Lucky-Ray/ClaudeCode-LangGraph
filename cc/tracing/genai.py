"""OTel gen_ai semantic convention integration.

Bridges CC's internal SpanContext to OpenTelemetry SDK, automatically
injecting gen_ai.* semantic attributes on every span. Uses the
opentelemetry-sdk (open-source, NOT any company-specific wrapper).

Three modes:
1. No OTel SDK installed → falls back to custom SpanContext (existing behavior)
2. genai mode → OTel TracerProvider + InMemorySpanProcessor + gen_ai attrs
3. otlp mode → OTel TracerProvider + BatchSpanProcessor + OTLPSpanExporter

Key difference from NooS:
  NooS wraps CrewAI's LLM calls with `cat` (携程 OTel封装) via monkey-patching.
  CC uses a self-contained TracerProvider that our own trace_span calls into,
  with gen_ai.* attributes mapped from our internal span names/attrs.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# gen_ai semantic attribute mappings — now defined in cc.tracing.semconv
# Re-exported here for backward compatibility (existing code imports from this module)
from cc.tracing.semconv import GEN_AI_ATTR_MAP  # noqa: F401

# gen_ai operation name mapping
_SPAN_OP_MAP: dict[str, str] = {
    "llm.": "chat",
    "tool.": "execute_tool",
    "compact": "summarize",
    "memory": "memory_extraction",
}


def _operation_name(span_name: str) -> str | None:
    for prefix, op in _SPAN_OP_MAP.items():
        if span_name.startswith(prefix):
            return op
    return None


def map_attributes(
    span_name: str,
    attributes: dict[str, Any],
    system: str = "anthropic",
) -> dict[str, Any]:
    """Map CC internal attributes to OTel gen_ai.* semantic keys.

    Unknown keys are preserved as-is so custom context (session_id, etc)
    is not lost.
    """
    out: dict[str, Any] = {"gen_ai.system": system}
    op = _operation_name(span_name)
    if op:
        out["gen_ai.operation.name"] = op

    for key, value in attributes.items():
        mapped = GEN_AI_ATTR_MAP.get(key, key)
        out[mapped] = value

    return out


# --- OTel SDK integration (lazy, open-source) ---


def build_otel_tracer(
    service_name: str = "cc-agent",
    system: str = "anthropic",
    exporter_type: str = "in_memory",
    endpoint: str | None = None,
) -> Any | None:
    """Build an OpenTelemetry Tracer with gen_ai attributes.

    Uses the standard opentelemetry-sdk (open-source). No company-specific
    dependencies.

    exporter_type:
      - "in_memory": InMemorySpanExporter (for testing/dev)
      - "console": ConsoleSpanExporter (for debugging)
      - "otlp": OTLPSpanExporter (for production collector)

    Returns None if opentelemetry-sdk is not installed.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except ImportError as e:
        logger.warning(
            "OTel tracing requested but opentelemetry-sdk not installed (%s). "
            "Install 'opentelemetry-api' + 'opentelemetry-sdk'. "
            "Falling back to custom span.",
            e,
        )
        return None

    resource = Resource.create({
        "service.name": service_name,
        "gen_ai.system": system,
    })
    provider = TracerProvider(resource=resource)

    span_exporter = _build_exporter(exporter_type, endpoint)
    if span_exporter is None:
        return None

    # Use SimpleSpanProcessor for dev (immediate export)
    # BatchSpanProcessor for production (batched, more efficient)
    if exporter_type == "otlp":
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        provider.add_span_processor(BatchSpanProcessor(span_exporter))
    else:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    tracer = provider.get_tracer("cc.tracing", "1.0.0")
    trace.set_tracer_provider(provider)
    return tracer


def _build_exporter(exporter_type: str, endpoint: str | None = None) -> Any | None:
    """Build the appropriate span exporter."""
    if exporter_type == "in_memory":
        try:
            from opentelemetry.sdk.trace.export import InMemorySpanExporter
            return InMemorySpanExporter()
        except ImportError:
            return None

    elif exporter_type == "console":
        try:
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter
            return ConsoleSpanExporter()
        except ImportError:
            return None

    elif exporter_type == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            # OTLP HTTP exporter posts directly to the given URL;
            # it does NOT append /v1/traces automatically.
            otlp_endpoint = endpoint
            if otlp_endpoint and not otlp_endpoint.endswith("/v1/traces"):
                otlp_endpoint = otlp_endpoint.rstrip("/") + "/v1/traces"
            raw = OTLPSpanExporter(endpoint=otlp_endpoint) if otlp_endpoint else OTLPSpanExporter()
            return SafeOTLPSpanExporter(raw)
        except ImportError as e:
            logger.warning(
                "OTLP exporter requested but 'opentelemetry-exporter-otlp-proto-http' "
                "not installed (%s). Install it or use 'genai' mode instead.",
                e,
            )
            # Degrade to console exporter
            try:
                from opentelemetry.sdk.trace.export import ConsoleSpanExporter
                logger.info("Degrading to ConsoleSpanExporter for OTLP fallback")
                return ConsoleSpanExporter()
            except ImportError:
                return None

    return None


def get_collected_spans() -> list[Any]:
    """Get spans from InMemorySpanExporter (for testing/verification).

    Only works when tracer was built with exporter_type="in_memory".
    """
    try:
        from opentelemetry.sdk.trace.export import InMemorySpanExporter
    except ImportError:
        return []

    # Find the InMemorySpanExporter in the current TracerProvider
    from opentelemetry import trace
    provider = trace.get_tracer_provider()
    if not hasattr(provider, "span_processors"):
        return []

    for processor in provider.span_processors:
        exporter = getattr(processor, "span_exporter", None)
        if isinstance(exporter, InMemorySpanExporter):
            return exporter.get_finished_spans()

    return []


# --- Legacy exporters (for bootstrap degradation path) ---


class OTelTracerExporter:
    """Bridge SpanContext → real OTel span via a tracer.

    Used by tests and the bootstrap degradation path. Takes a tracer
    (from build_otel_tracer or a mock) and converts CC's SpanContext
    into real OTel spans with gen_ai.* attribute mapping.
    """

    def __init__(self, tracer: Any) -> None:
        self._tracer = tracer

    def export(self, span: Any) -> None:
        attrs = map_attributes(span.name, span.attributes)
        if span.error:
            attrs["error"] = True
            attrs["error.message"] = span.error
        otel_span = self._tracer.start_span(span.name, attributes=attrs)
        otel_span.end()


class GenAISpanExporter:
    """Rename CC span attributes to gen_ai conventions, then delegate.

    Used as a degradation fallback when OTel SDK is not available.
    Wraps any SpanExporter (e.g. FileExporter) and remaps attributes.
    """

    def __init__(self, inner: Any, system: str = "anthropic") -> None:
        self._inner = inner
        self._system = system

    def export(self, span: Any) -> None:
        from cc.tracing.span import SpanContext
        remapped = SpanContext(
            name=span.name,
            attributes=map_attributes(span.name, span.attributes, self._system),
            start_time=span.start_time,
            end_time=span.end_time,
            error=span.error,
        )
        self._inner.export(remapped)


def build_otlp_exporter(
    endpoint: str | None = None,
    service_name: str = "cc-agent",
    system: str = "anthropic",
) -> Any | None:
    """Build an OTLP-backed exporter (legacy interface for bootstrap).

    Returns an OTelTracerExporter wrapping a real OTLP SpanExporter,
    or None if OTel SDK is not installed (degradation path).
    """
    tracer = build_otel_tracer(
        service_name=service_name,
        system=system,
        exporter_type="otlp",
        endpoint=endpoint,
    )
    return tracer


class SafeOTLPSpanExporter:
    """Wraps an OTLPSpanExporter with error protection.

    Prevents OTLP export failures from crashing or slowing down
    the main agent flow. All exceptions are caught and logged at
    debug level. Returns FAILURE on export errors so the SDK
    can retry later if configured.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def export(self, spans: Any) -> Any:
        try:
            return self._inner.export(spans)
        except Exception as e:
            logger.debug("OTLP span export failed: %s", e)
            try:
                from opentelemetry.sdk.trace.export import SpanExportResult
                return SpanExportResult.FAILURE
            except ImportError:
                return None

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception:
            pass

    def force_flush(self, timeout_millis: int = 30000) -> Any:
        try:
            return self._inner.force_flush(timeout_millis)
        except Exception:
            return None