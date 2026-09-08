"""Tests for OTel gen_ai semantic integration.

Covers: gen_ai.* attribute mapping, OTel tracer mode, span attribute
forwarding, InMemorySpanExporter verification, EventBus activation on
tracing setup, degradation path when OTel SDK absent.
"""

from __future__ import annotations

import pytest

from cc.tracing.genai import (
    GEN_AI_ATTR_MAP,
    map_attributes,
    build_otel_tracer,
    get_collected_spans,
    GenAISpanExporter,
)
from cc.tracing.span import (
    SpanContext,
    SpanExporter,
    configure_tracing,
    set_otel_tracer,
    get_otel_tracer,
    trace_span_sync,
)


# --- Attribute mapping tests ---


class TestGenAiAttrMap:
    def test_model_mapped_to_request_model(self):
        attrs = map_attributes("llm.call", {"model": "claude-sonnet-4"})
        assert attrs["gen_ai.request.model"] == "claude-sonnet-4"

    def test_input_tokens_mapped(self):
        attrs = map_attributes("llm.call", {"input_tokens": 3200})
        assert attrs["gen_ai.usage.input_tokens"] == 3200

    def test_output_tokens_mapped(self):
        attrs = map_attributes("llm.call", {"output_tokens": 500})
        assert attrs["gen_ai.usage.output_tokens"] == 500

    def test_tool_name_mapped(self):
        attrs = map_attributes("tool.bash", {"tool_name": "bash"})
        assert attrs["gen_ai.tool.name"] == "bash"

    def test_operation_name_llm(self):
        attrs = map_attributes("llm.call", {})
        assert attrs["gen_ai.operation.name"] == "chat"

    def test_operation_name_tool(self):
        attrs = map_attributes("tool.bash", {})
        assert attrs["gen_ai.operation.name"] == "execute_tool"

    def test_operation_name_compact(self):
        attrs = map_attributes("compact", {})
        assert attrs["gen_ai.operation.name"] == "summarize"

    def test_operation_name_memory(self):
        attrs = map_attributes("memory.extract", {})
        assert attrs["gen_ai.operation.name"] == "memory_extraction"

    def test_system_default_anthropic(self):
        attrs = map_attributes("llm.call", {})
        assert attrs["gen_ai.system"] == "anthropic"

    def test_system_openai_override(self):
        attrs = map_attributes("llm.call", {}, system="openai")
        assert attrs["gen_ai.system"] == "openai"

    def test_unknown_key_preserved(self):
        attrs = map_attributes("llm.call", {"custom_key": "custom_value"})
        assert attrs["custom_key"] == "custom_value"

    def test_session_id_preserved(self):
        attrs = map_attributes("llm.call", {"session_id": "abc-123"})
        assert attrs["session_id"] == "abc-123"

    def test_all_mapped_keys_in_dict(self):
        for cc_key, otel_key in GEN_AI_ATTR_MAP.items():
            attrs = map_attributes("llm.call", {cc_key: "test"})
            assert otel_key in attrs


# --- OTel tracer mode tests (require opentelemetry-sdk) ---


class TestOtelTracer:
    def test_build_otel_tracer_in_memory(self):
        tracer = build_otel_tracer(exporter_type="in_memory")
        if tracer is None:
            pytest.skip("opentelemetry-sdk not installed")
        assert tracer is not None

    @pytest.mark.asyncio
    async def test_trace_span_with_otel_tracer(self):
        tracer = build_otel_tracer(exporter_type="in_memory")
        if tracer is None:
            pytest.skip("opentelemetry-sdk not installed")

        set_otel_tracer(tracer)
        try:
            async with trace_span("llm.call", model="claude-sonnet-4") as span:
                span.set_attribute("input_tokens", 3200)
                span.set_attribute("output_tokens", 500)

            # Verify spans were collected
            spans = get_collected_spans()
            assert len(spans) >= 1
            span_data = spans[-1]

            # Check gen_ai.* attributes
            attrs = dict(span_data.attributes)
            assert attrs.get("gen_ai.request.model") == "claude-sonnet-4"
            assert attrs.get("gen_ai.usage.input_tokens") == 3200
            assert attrs.get("gen_ai.usage.output_tokens") == 500
            assert attrs.get("gen_ai.operation.name") == "chat"
            assert attrs.get("gen_ai.system") == "anthropic"
        finally:
            set_otel_tracer(None)

    def test_trace_span_sync_with_otel(self):
        tracer = build_otel_tracer(exporter_type="in_memory")
        if tracer is None:
            pytest.skip("opentelemetry-sdk not installed")

        set_otel_tracer(tracer)
        try:
            with trace_span_sync("tool.bash", tool_name="bash") as span:
                span.set_attribute("duration_ms", 150)

            spans = get_collected_spans()
            assert len(spans) >= 1
            attrs = dict(spans[-1].attributes)
            assert attrs.get("gen_ai.tool.name") == "bash"
            assert attrs.get("gen_ai.operation.name") == "execute_tool"
        finally:
            set_otel_tracer(None)


class TestOtelTracerDegradation:
    def test_custom_mode_when_no_otel_tracer(self):
        set_otel_tracer(None)
        assert get_otel_tracer() is None

        # Should still work with custom SpanContext
        with trace_span_sync("llm.call", model="test") as span:
            assert isinstance(span, SpanContext)
            span.set_attribute("tokens", 100)

        assert span.attributes["tokens"] == 100


class TestGenAISpanExporter:
    def test_remaps_and_delegates(self):
        received = []

        class FakeExporter(SpanExporter):
            def export(self, span):
                received.append(span)

        genai_exporter = GenAISpanExporter(FakeExporter(), system="openai")
        span = SpanContext(
            name="llm.call",
            attributes={"model": "gpt-4", "input_tokens": 100},
            start_time=0.0,
            end_time=1.0,
        )
        genai_exporter.export(span)

        assert len(received) == 1
        assert received[0].attributes["gen_ai.request.model"] == "gpt-4"
        assert received[0].attributes["gen_ai.usage.input_tokens"] == 100
        assert received[0].attributes["gen_ai.system"] == "openai"
        assert received[0].attributes["gen_ai.operation.name"] == "chat"