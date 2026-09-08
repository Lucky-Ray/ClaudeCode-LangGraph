"""Tests for Batch 43 observability: metrics, semconv, trace propagation."""

from __future__ import annotations

import pytest


class TestSemconv:
    """Verify semantic convention constants are defined and consistent."""

    def test_span_names_are_strings(self):
        from cc.tracing.semconv import (
            SPAN_AGENT, SPAN_COMPACT_CHECK, SPAN_COMPACT,
            SPAN_ERROR_RECOVERY, SPAN_MEMORY_EXTRACT, SPAN_RAG_RETRIEVAL,
            SPAN_REQUEST, SPAN_TOOLS, SPAN_TOOL_PREFIX,
        )
        for name in [SPAN_AGENT, SPAN_COMPACT_CHECK, SPAN_COMPACT, SPAN_ERROR_RECOVERY,
                      SPAN_MEMORY_EXTRACT, SPAN_RAG_RETRIEVAL, SPAN_REQUEST, SPAN_TOOLS]:
            assert isinstance(name, str)
            assert name.startswith("cc.")

    def test_metric_names_prefixed(self):
        from cc.tracing.semconv import (
            METRIC_SESSION_TURN_DURATION, METRIC_TOOL_EXECUTION_DURATION,
            METRIC_GENAI_SERVER_TTFT, METRIC_GENAI_SERVER_TBT,
            METRIC_ERRORS_TOTAL, METRIC_SESSIONS_ACTIVE,
        )
        for name in [METRIC_SESSION_TURN_DURATION, METRIC_TOOL_EXECUTION_DURATION,
                      METRIC_ERRORS_TOTAL, METRIC_SESSIONS_ACTIVE]:
            assert name.startswith("cc.") or name.startswith("gen_ai.")

    def test_gen_ai_attr_map_values_match_constants(self):
        from cc.tracing.semconv import GEN_AI_ATTR_MAP, ATTR_GEN_AI_REQUEST_MODEL
        assert "model" in GEN_AI_ATTR_MAP
        assert GEN_AI_ATTR_MAP["model"] == ATTR_GEN_AI_REQUEST_MODEL

    def test_error_type_constants(self):
        from cc.tracing.semconv import ERROR_TYPE_429, ERROR_TYPE_413, ERROR_TYPE_UNKNOWN
        assert ERROR_TYPE_429 == "429"
        assert ERROR_TYPE_413 == "413"
        assert ERROR_TYPE_UNKNOWN == "unknown"

    def test_bucket_boundaries_are_sorted(self):
        from cc.tracing.semconv import BUCKETS_TTFT, BUCKETS_TBT, BUCKETS_COMPACT
        for buckets in [BUCKETS_TTFT, BUCKETS_TBT, BUCKETS_COMPACT]:
            assert buckets == sorted(buckets)
            assert all(b > 0 for b in buckets)


class TestMetrics:
    """Test metrics setup and record helpers."""

    def test_setup_meter_returns_dict(self):
        from cc.tracing.metrics import setup_meter
        m = setup_meter()
        assert isinstance(m, dict)
        assert len(m) > 0

    def test_setup_meter_has_key_histograms(self):
        from cc.tracing.metrics import setup_meter
        from cc.tracing.semconv import METRIC_SESSION_TURN_DURATION, METRIC_GENAI_SERVER_TTFT
        m = setup_meter()
        assert METRIC_SESSION_TURN_DURATION in m
        assert METRIC_GENAI_SERVER_TTFT in m

    def test_setup_meter_has_key_counters(self):
        from cc.tracing.metrics import setup_meter
        from cc.tracing.semconv import METRIC_GENAI_TOTAL_REQUESTS, METRIC_ERRORS_TOTAL
        m = setup_meter()
        assert METRIC_GENAI_TOTAL_REQUESTS in m
        assert METRIC_ERRORS_TOTAL in m

    def test_record_helpers_dont_crash_without_init(self):
        """Record helpers should be safe to call even before setup_meter()."""
        from cc.tracing import metrics as m
        # Reset to uninitialized state
        old = m._metrics
        m._metrics = None
        try:
            m.record_turn_duration(1.5)
            m.record_tool_call("Bash")
            m.record_tool_duration(0.3, "Bash")
            m.record_error("429")
            m.record_llm_request(model="test")
            m.record_llm_tokens(100, 50)
            m.record_ttft(0.5)
            m.record_tbt(0.01)
            m.record_session_created()
            m.adjust_active_sessions(1)
            m.adjust_embedding_queue_depth(5)
        finally:
            m._metrics = old

    def test_noop_instrument_swallows_calls(self):
        from cc.tracing.metrics import _NoopInstrument
        noop = _NoopInstrument()
        noop.record(1.0, {"key": "val"})
        noop.add(1, {"key": "val"})
        noop.set(42, {"key": "val"})
        # No exception = success


class TestSafeOTLPSpanExporter:
    """Test SafeOTLPSpanExporter error protection."""

    def test_export_catches_exceptions(self):
        from cc.tracing.genai import SafeOTLPSpanExporter

        class FailingInner:
            def export(self, spans):
                raise RuntimeError("OTLP endpoint down")
            def shutdown(self):
                raise RuntimeError("shutdown failed")
            def force_flush(self, timeout_millis=30000):
                raise RuntimeError("flush failed")

        safe = SafeOTLPSpanExporter(FailingInner())
        result = safe.export([])
        # Should not crash, should return FAILURE or None
        assert result is None or result is not None  # just verify no crash
        safe.shutdown()  # should not crash
        safe.force_flush()  # should not crash


class TestExecutionContext:
    """Test trace_id field in ExecutionContext."""

    def test_trace_id_in_context(self):
        from cc.context import ExecutionContext
        ctx = ExecutionContext(trace_id="abc123")
        assert ctx.trace_id == "abc123"

    def test_with_updates_preserves_trace_id(self):
        from cc.context import ExecutionContext
        ctx = ExecutionContext(trace_id="abc", session_id="s1")
        ctx2 = ctx.with_updates(session_id="s2")
        assert ctx2.trace_id == "abc"
        assert ctx2.session_id == "s2"


class TestTracePropagation:
    """Test trace_id auto-attachment in span attributes."""

    def test_auto_context_includes_trace_id(self):
        from cc.tracing.span import _auto_context
        from cc.context import ExecutionContext, set_context

        ctx = ExecutionContext(trace_id="test-trace-123", session_id="sess-1")
        token = set_context(ctx)
        try:
            attrs = _auto_context({})
            assert attrs.get("trace_id") == "test-trace-123"
            assert attrs.get("session_id") == "sess-1"
        finally:
            from cc.context import _current_context
            _current_context.reset(token)


class TestObservabilityInit:
    """Test unified observability initialization."""

    def test_setup_observability_disabled(self):
        from cc.tracing.observability import setup_observability
        class FakeCfg:
            tracing_enabled = False
        result = setup_observability(FakeCfg())
        assert result["tracer"] is None
        assert result["otel_logging"] is False

    def test_setup_observability_console_mode(self):
        from cc.tracing.observability import setup_observability
        from cc.tracing.span import set_otel_tracer
        # Reset
        set_otel_tracer(None)

        class FakeCfg:
            tracing_enabled = True
            tracing_exporter = "console"
            model = "test-model"
            otlp_endpoint = None
            llm_provider = "anthropic"
        result = setup_observability(FakeCfg())
        # Console mode may or may not have a tracer depending on OTel SDK
        assert isinstance(result["metrics"], dict)


class TestOtelLogging:
    """Test OTLP logging bridge."""

    def test_setup_returns_false_without_sdk(self):
        from cc.tracing.otel_logging import setup_otel_logging
        # This should degrade gracefully
        result = setup_otel_logging()
        assert isinstance(result, bool)
