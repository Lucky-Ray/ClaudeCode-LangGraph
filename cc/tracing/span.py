"""Core tracing span implementation.

Two modes:
1. Default (no OTel SDK): uses custom SpanContext + time.perf_counter.
   Zero external dependencies. Exporters receive SpanContext objects.
2. OTel mode (genai/otlp config): uses opentelemetry-sdk Tracer.
   Spans carry gen_ai.* semantic attributes automatically.

The mode is determined by whether an OTel Tracer has been set via
set_otel_tracer(). Default is None (custom mode).
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Global exporter list — empty means noop (no overhead)
_exporters: list[SpanExporter] = []

# OTel Tracer — None means custom mode (no SDK dependency)
_otel_tracer: Any | None = None


@dataclass
class SpanContext:
    """Mutable span context — allows setting attributes during execution."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.perf_counter()
        return (end - self.start_time) * 1000

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


class SpanExporter:
    """Base class for span exporters. Subclass and override export()."""

    def export(self, span: SpanContext) -> None:
        pass


def configure_tracing(*exporters: SpanExporter) -> None:
    """Configure global tracing exporters."""
    global _exporters
    _exporters = list(exporters)


def set_otel_tracer(tracer: Any | None) -> None:
    """Set or clear the OTel tracer. None = custom mode."""
    global _otel_tracer
    _otel_tracer = tracer


def get_otel_tracer() -> Any | None:
    """Get the current OTel tracer (None if in custom mode)."""
    return _otel_tracer


def _emit_span(span: SpanContext) -> None:
    """Emit a completed span to all configured exporters."""
    for exporter in _exporters:
        try:
            exporter.export(span)
        except Exception as e:
            logger.debug("Span export error (%s): %s", exporter.__class__.__name__, e)


def _auto_context(attributes: dict[str, Any]) -> dict[str, Any]:
    """Auto-attach execution context fields to attributes."""
    try:
        from cc.context import get_context
        ctx = get_context()
        if ctx is not None:
            if ctx.session_id:
                attributes.setdefault("session_id", ctx.session_id)
            if ctx.request_id:
                attributes.setdefault("request_id", ctx.request_id)
            if ctx.trace_id:
                attributes.setdefault("trace_id", ctx.trace_id)
            attributes.setdefault("mode", ctx.mode)
    except ImportError:
        pass
    return attributes


@asynccontextmanager
async def trace_span(name: str, **attributes: Any):
    """Async context manager for tracing a code block.

    Two modes:
    1. Custom mode (no OTel tracer): yields SpanContext, exporters get it.
    2. OTel mode (tracer set): creates real OTel span with gen_ai.* attrs.

    If no exporters AND no OTel tracer configured, this is zero-cost.
    """
    attributes = _auto_context(dict(attributes))

    if _otel_tracer is not None:
        # OTel mode: use real tracer with gen_ai semantic attributes
        from cc.tracing.genai import map_attributes
        otel_attrs = map_attributes(name, attributes)

        with _otel_tracer.start_as_current_span(name, attributes=otel_attrs) as otel_span:
            # Create a thin wrapper that forwards set_attribute to OTel span
            span = _OtelSpanWrapper(otel_span, name, attributes)
            try:
                yield span
            except Exception as e:
                otel_span.set_attribute("error", True)
                otel_span.set_attribute("error.message", str(e))
                otel_span.record_exception(e)
                raise
            finally:
                if span.error:
                    otel_span.set_attribute("error", True)
                    otel_span.set_attribute("error.message", span.error)
    else:
        # Custom mode: original SpanContext behavior
        span = SpanContext(name=name, attributes=attributes)
        try:
            yield span
        except Exception as e:
            span.error = str(e)
            raise
        finally:
            span.end_time = time.perf_counter()
            if _exporters:
                _emit_span(span)


@contextmanager
def trace_span_sync(name: str, **attributes: Any):
    """Synchronous version of trace_span for non-async code paths."""
    attributes = _auto_context(dict(attributes))

    if _otel_tracer is not None:
        from cc.tracing.genai import map_attributes
        otel_attrs = map_attributes(name, attributes)

        with _otel_tracer.start_as_current_span(name, attributes=otel_attrs) as otel_span:
            span = _OtelSpanWrapper(otel_span, name, attributes)
            try:
                yield span
            except Exception as e:
                otel_span.set_attribute("error", True)
                otel_span.set_attribute("error.message", str(e))
                otel_span.record_exception(e)
                raise
    else:
        span = SpanContext(name=name, attributes=attributes)
        try:
            yield span
        except Exception as e:
            span.error = str(e)
            raise
        finally:
            span.end_time = time.perf_counter()
            if _exporters:
                _emit_span(span)


class _OtelSpanWrapper:
    """Thin wrapper that forwards set_attribute calls to the real OTel span.

    Also stores attributes locally so custom exporters (if any) can read them.
    """

    def __init__(self, otel_span: Any, name: str, attributes: dict[str, Any]) -> None:
        self._otel_span = otel_span
        self._name = name
        self._attributes = attributes
        self.error: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        """Set attribute on both OTel span and local dict."""
        # Map to gen_ai semantic key if known
        from cc.tracing.genai import GEN_AI_ATTR_MAP
        otel_key = GEN_AI_ATTR_MAP.get(key, key)
        self._otel_span.set_attribute(otel_key, value)
        self._attributes[key] = value

    @property
    def name(self) -> str:
        return self._name

    @property
    def attributes(self) -> dict[str, Any]:
        return self._attributes