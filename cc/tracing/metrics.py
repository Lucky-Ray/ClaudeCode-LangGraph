"""Metrics setup and record helpers for CC agent observability.

Provides setup_meter() which returns a metrics registry with all
Histogram / Counter / Gauge definitions. Also provides convenience
record_xxx() functions that are safe to call even when metrics
are not initialized (zero-cost noop fallback).

Uses opentelemetry-sdk when available; falls back to a lightweight
noop implementation that keeps the same API surface.
"""

from __future__ import annotations

import logging
from typing import Any

from cc.tracing.semconv import (
    BUCKETS_COMPACT,
    BUCKETS_DURATION_FAST,
    BUCKETS_DURATION_MEDIUM,
    BUCKETS_DURATION_SLOW,
    BUCKETS_LATENCY_MS,
    BUCKETS_TBT,
    BUCKETS_TTFT,
    METRIC_COMPACT_DURATION,
    METRIC_EMBEDDING_QUEUE_DEPTH,
    METRIC_EMBEDDING_FLUSH_DURATION,
    METRIC_ERRORS_TOTAL,
    METRIC_GENAI_SERVER_TBT,
    METRIC_GENAI_SERVER_TTFT,
    METRIC_GENAI_TOTAL_REQUESTS,
    METRIC_GENAI_USAGE_INPUT_TOKENS,
    METRIC_GENAI_USAGE_OUTPUT_TOKENS,
    METRIC_RAG_RETRIEVAL_DURATION,
    METRIC_RAG_RETRIEVAL_REQUESTS,
    METRIC_SESSION_TURN_DURATION,
    METRIC_SESSIONS_ACTIVE,
    METRIC_SESSIONS_CREATED,
    METRIC_SESSIONS_TURNS,
    METRIC_TOOL_CALLS,
    METRIC_TOOL_EXECUTION_DURATION,
)

logger = logging.getLogger(__name__)

# Global metrics dict — populated by setup_meter(), used by record_* helpers
_metrics: dict[str, Any] | None = None


# ── Noop instrument (fallback when OTel SDK unavailable) ────────────────────

class _NoopInstrument:
    """Noop instrument that swallows all record/call attempts."""

    def record(self, value: float, attributes: dict[str, str] | None = None) -> None:
        pass

    def add(self, amount: float | int, attributes: dict[str, str] | None = None) -> None:
        pass

    def set(self, value: float | int, attributes: dict[str, str] | None = None) -> None:
        pass


class _NoopMeterProvider:
    """Returns noop instruments for any metric name."""

    def create_histogram(self, name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument()

    def create_counter(self, name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument()

    def create_up_down_counter(self, name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument()

    def create_gauge(self, name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument()


# ── Metric definitions ──────────────────────────────────────────────────────

def setup_meter(service_name: str = "cc-agent", otlp_endpoint: str | None = None) -> dict[str, Any]:
    """Create and return a metrics dict with all instruments.

    Returns a dict mapping metric name → OTel instrument (or noop fallback).
    Call once during bootstrap; store result in _metrics global for
    record_* helpers.
    """
    global _metrics

    meter = _get_meter(service_name, otlp_endpoint=otlp_endpoint)
    m: dict[str, Any] = {}

    # Histograms
    m[METRIC_SESSION_TURN_DURATION] = meter.create_histogram(
        name=METRIC_SESSION_TURN_DURATION,
        description="Duration of a single agent turn (user prompt → final response)",
        unit="s",
    )
    m[METRIC_TOOL_EXECUTION_DURATION] = meter.create_histogram(
        name=METRIC_TOOL_EXECUTION_DURATION,
        description="Duration of a single tool execution",
        unit="s",
    )
    m[METRIC_RAG_RETRIEVAL_DURATION] = meter.create_histogram(
        name=METRIC_RAG_RETRIEVAL_DURATION,
        description="Duration of RAG memory retrieval",
        unit="s",
    )
    m[METRIC_COMPACT_DURATION] = meter.create_histogram(
        name=METRIC_COMPACT_DURATION,
        description="Duration of context compaction",
        unit="s",
    )
    m[METRIC_GENAI_SERVER_TTFT] = meter.create_histogram(
        name=METRIC_GENAI_SERVER_TTFT,
        description="Time to first token from LLM",
        unit="s",
    )
    m[METRIC_GENAI_SERVER_TBT] = meter.create_histogram(
        name=METRIC_GENAI_SERVER_TBT,
        description="Average time between output tokens",
        unit="s",
    )
    m[METRIC_EMBEDDING_FLUSH_DURATION] = meter.create_histogram(
        name=METRIC_EMBEDDING_FLUSH_DURATION,
        description="Duration of embedding queue batch flush",
        unit="s",
    )

    # Counters
    m[METRIC_GENAI_TOTAL_REQUESTS] = meter.create_counter(
        name=METRIC_GENAI_TOTAL_REQUESTS,
        description="Total LLM API requests",
    )
    m[METRIC_GENAI_USAGE_INPUT_TOKENS] = meter.create_counter(
        name=METRIC_GENAI_USAGE_INPUT_TOKENS,
        description="Cumulative input tokens consumed",
    )
    m[METRIC_GENAI_USAGE_OUTPUT_TOKENS] = meter.create_counter(
        name=METRIC_GENAI_USAGE_OUTPUT_TOKENS,
        description="Cumulative output tokens produced",
    )
    m[METRIC_TOOL_CALLS] = meter.create_counter(
        name=METRIC_TOOL_CALLS,
        description="Total tool invocations",
    )
    m[METRIC_RAG_RETRIEVAL_REQUESTS] = meter.create_counter(
        name=METRIC_RAG_RETRIEVAL_REQUESTS,
        description="Total RAG retrieval requests",
    )
    m[METRIC_ERRORS_TOTAL] = meter.create_counter(
        name=METRIC_ERRORS_TOTAL,
        description="Total errors by type",
    )
    m[METRIC_SESSIONS_CREATED] = meter.create_counter(
        name=METRIC_SESSIONS_CREATED,
        description="Total sessions created",
    )
    m[METRIC_SESSIONS_TURNS] = meter.create_counter(
        name=METRIC_SESSIONS_TURNS,
        description="Total conversation turns across all sessions",
    )

    # Gauges (use UpDownCounter as OTel Gauge requires periodic callbacks)
    m[METRIC_SESSIONS_ACTIVE] = meter.create_up_down_counter(
        name=METRIC_SESSIONS_ACTIVE,
        description="Currently active concurrent sessions",
    )
    m[METRIC_EMBEDDING_QUEUE_DEPTH] = meter.create_up_down_counter(
        name=METRIC_EMBEDDING_QUEUE_DEPTH,
        description="EmbeddingQueue pending items",
    )

    _metrics = m
    return m


def _get_meter(service_name: str, otlp_endpoint: str | None = None) -> Any:
    """Get an OTel Meter with OTLP export + Prometheus scrape endpoint."""
    try:
        from opentelemetry import metrics as _otel_metrics
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource

        resource = Resource.create({"service.name": service_name})

        readers: list[Any] = []

        # OTLP push export disabled — Tempo only accepts traces on /v1/traces.
        # Metrics use Prometheus scrape endpoint instead (pull model).

        # Prometheus scrape endpoint (Prometheus pulls from this port)
        try:
            from opentelemetry.exporter.prometheus import PrometheusMetricReader
            prom_reader = PrometheusMetricReader()
            readers.append(prom_reader)
            # Start prometheus_client HTTP server for scraping
            from prometheus_client import start_http_server
            start_http_server(port=8889)
            logger.info("Prometheus metrics endpoint exposed on :8889/metrics")
        except ImportError:
            logger.debug("Prometheus metric reader not available (install opentelemetry-exporter-prometheus)")
        except OSError:
            logger.debug("Prometheus metrics port 8889 already in use")

        provider = MeterProvider(resource=resource, metric_readers=readers)
        _otel_metrics.set_meter_provider(provider)
        return provider.get_meter("cc.tracing.metrics", "1.0.0")
    except ImportError:
        logger.debug("opentelemetry-sdk not installed, metrics are noop")
        return _NoopMeterProvider()


def get_metrics() -> dict[str, Any]:
    """Return the current metrics dict (or empty noop dict if not initialized)."""
    if _metrics is None:
        return {}
    return _metrics


def _instrument(name: str) -> Any:
    """Get an instrument by name, or noop if metrics not initialized."""
    if _metrics is None:
        return _NoopInstrument()
    return _metrics.get(name, _NoopInstrument())


# ── Convenience record helpers ──────────────────────────────────────────────

def record_turn_duration(duration_s: float, model: str = "", session_id: str = "") -> None:
    attrs = {}
    if model:
        attrs["model"] = model
    if session_id:
        attrs["session_id"] = session_id
    _instrument(METRIC_SESSION_TURN_DURATION).record(duration_s, attrs or None)


def record_tool_duration(duration_s: float, tool_name: str, is_error: bool = False) -> None:
    attrs = {"tool_name": tool_name, "is_error": str(is_error).lower()}
    _instrument(METRIC_TOOL_EXECUTION_DURATION).record(duration_s, attrs)


def record_tool_call(tool_name: str, is_error: bool = False) -> None:
    attrs = {"tool_name": tool_name, "is_error": str(is_error).lower()}
    _instrument(METRIC_TOOL_CALLS).add(1, attrs)


def record_rag_retrieval(duration_s: float, strategy: str, hits: int) -> None:
    _instrument(METRIC_RAG_RETRIEVAL_DURATION).record(duration_s, {"strategy": strategy})
    _instrument(METRIC_RAG_RETRIEVAL_REQUESTS).add(1, {"strategy": strategy})


def record_compact_duration(duration_s: float, strategy: str = "") -> None:
    attrs = {"strategy": strategy} if strategy else None
    _instrument(METRIC_COMPACT_DURATION).record(duration_s, attrs)


def record_ttft(duration_s: float, model: str = "") -> None:
    attrs = {"model": model} if model else None
    _instrument(METRIC_GENAI_SERVER_TTFT).record(duration_s, attrs)


def record_tbt(duration_s: float, model: str = "") -> None:
    attrs = {"model": model} if model else None
    _instrument(METRIC_GENAI_SERVER_TBT).record(duration_s, attrs)


def record_llm_request(model: str = "", provider: str = "") -> None:
    attrs = {}
    if model:
        attrs["model"] = model
    if provider:
        attrs["provider"] = provider
    _instrument(METRIC_GENAI_TOTAL_REQUESTS).add(1, attrs or None)


def record_llm_tokens(input_tokens: int, output_tokens: int, model: str = "") -> None:
    attrs = {"model": model} if model else None
    _instrument(METRIC_GENAI_USAGE_INPUT_TOKENS).add(input_tokens, attrs)
    _instrument(METRIC_GENAI_USAGE_OUTPUT_TOKENS).add(output_tokens, attrs)


def record_error(error_type: str) -> None:
    _instrument(METRIC_ERRORS_TOTAL).add(1, {"type": error_type})


def record_session_created() -> None:
    _instrument(METRIC_SESSIONS_CREATED).add(1)


def record_session_turn() -> None:
    _instrument(METRIC_SESSIONS_TURNS).add(1)


def adjust_active_sessions(delta: int) -> None:
    _instrument(METRIC_SESSIONS_ACTIVE).add(delta)


def adjust_embedding_queue_depth(delta: int) -> None:
    _instrument(METRIC_EMBEDDING_QUEUE_DEPTH).add(delta)


def record_embedding_flush(duration_s: float, batch_size: int) -> None:
    _instrument(METRIC_EMBEDDING_FLUSH_DURATION).record(duration_s, {"batch_size": str(batch_size)})
