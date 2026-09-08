"""Tests for gen_ai semantic-convention span export (Batch 13)."""

from __future__ import annotations

from typing import Any

from cc.tracing.genai import (
    GenAISpanExporter,
    OTelTracerExporter,
    map_attributes,
)
from cc.tracing.span import SpanContext, SpanExporter


class _Recorder(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[SpanContext] = []

    def export(self, span: SpanContext) -> None:
        self.spans.append(span)


class TestMapAttributes:
    def test_renames_llm_keys(self) -> None:
        attrs = map_attributes(
            "llm.call",
            {"model": "claude", "input_tokens": 3, "output_tokens": 5},
        )
        assert attrs["gen_ai.request.model"] == "claude"
        assert attrs["gen_ai.usage.input_tokens"] == 3
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.operation.name"] == "chat"
        assert attrs["gen_ai.system"] == "anthropic"

    def test_preserves_unknown_keys(self) -> None:
        attrs = map_attributes("llm.call", {"session_id": "s1", "mode": "cli"})
        assert attrs["session_id"] == "s1"
        assert attrs["mode"] == "cli"

    def test_tool_operation(self) -> None:
        attrs = map_attributes("tool.execute", {"tool_name": "Bash"})
        assert attrs["gen_ai.operation.name"] == "execute_tool"
        assert attrs["gen_ai.tool.name"] == "Bash"


class TestGenAISpanExporter:
    def test_forwards_remapped_span(self) -> None:
        rec = _Recorder()
        exporter = GenAISpanExporter(rec)
        span = SpanContext(name="llm.call", attributes={"model": "claude"})
        span.end_time = span.start_time + 0.01
        exporter.export(span)
        assert len(rec.spans) == 1
        forwarded = rec.spans[0]
        assert forwarded.attributes["gen_ai.request.model"] == "claude"
        # Original span untouched
        assert span.attributes == {"model": "claude"}


class _FakeOTelSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}
        self.ended = False

    def set_attribute(self, k: str, v: Any) -> None:
        self.attributes[k] = v

    def end(self) -> None:
        self.ended = True


class _FakeTracer:
    def __init__(self) -> None:
        self.started: list[_FakeOTelSpan] = []

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> _FakeOTelSpan:
        span = _FakeOTelSpan()
        span.attributes.update(attributes or {})
        span.name = name  # type: ignore[attr-defined]
        self.started.append(span)
        return span


class TestOTelTracerExporter:
    def test_emits_and_ends_span(self) -> None:
        tracer = _FakeTracer()
        exporter = OTelTracerExporter(tracer)
        span = SpanContext(name="llm.call", attributes={"model": "claude"})
        exporter.export(span)
        assert len(tracer.started) == 1
        emitted = tracer.started[0]
        assert emitted.attributes["gen_ai.request.model"] == "claude"
        assert emitted.ended is True

    def test_records_error(self) -> None:
        tracer = _FakeTracer()
        exporter = OTelTracerExporter(tracer)
        span = SpanContext(name="tool.execute", attributes={})
        span.error = "boom"
        exporter.export(span)
        emitted = tracer.started[0]
        assert emitted.attributes["error"] is True
        assert emitted.attributes["error.message"] == "boom"
