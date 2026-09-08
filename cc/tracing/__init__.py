"""Lightweight tracing for the CC harness system.

Provides a zero-dependency trace_span context manager that records timing
and attributes for key operations (LLM calls, tool execution, compaction).

Default: no output (noop). Enable exporters via configure_tracing().

Two modes:
1. Custom mode (default): uses SpanContext + custom exporters.
   Zero external deps. No overhead when no exporters configured.
2. OTel mode: uses opentelemetry-sdk Tracer with gen_ai.* semantic
   attributes. Set via set_otel_tracer() or bootstrap config.

Usage:
    from cc.tracing import trace_span

    async with trace_span("llm.call", model="claude-sonnet-4") as span:
        result = await call_llm(...)
        span.set_attribute("tokens", result.usage.input_tokens)
"""

from cc.tracing.span import (
    SpanContext,
    SpanExporter,
    configure_tracing,
    trace_span,
    trace_span_sync,
    set_otel_tracer,
    get_otel_tracer,
)

__all__ = [
    "SpanContext",
    "SpanExporter",
    "configure_tracing",
    "trace_span",
    "trace_span_sync",
    "set_otel_tracer",
    "get_otel_tracer",
]