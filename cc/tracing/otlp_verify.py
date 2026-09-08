"""OTLP end-to-end verification script.

Verifies that the CC tracing pipeline correctly exports spans to an
OpenTelemetry Collector via OTLP/gRPC or OTLP/HTTP.

Prerequisites:
    pip install opentelemetry-sdk opentelemetry-exporter-otlp

Usage:
    # Start a local collector (e.g., via docker):
    # docker run -p 4317:4317 otel/opentelemetry-collector:latest

    # Run verification:
    python -m cc.tracing.otlp_verify

    # Or with a custom endpoint:
    CC_OTLP_ENDPOINT=http://localhost:4317 python -m cc.tracing.otlp_verify
"""

from __future__ import annotations

import logging
import sys
import time

logger = logging.getLogger(__name__)


def verify_otlp_export() -> bool:
    """Run an end-to-end OTLP export verification.

    Steps:
    1. Check opentelemetry-sdk is installed
    2. Build an OTLP exporter via cc.tracing.genai.build_otlp_exporter()
    3. Create a synthetic span simulating an LLM call
    4. Export it via the OTLP bridge
    5. Verify no exceptions (actual collector receipt requires collector logs)

    Returns:
        True if export succeeded without errors, False otherwise.
    """
    print("=" * 60)
    print("CC OTLP End-to-End Verification")
    print("=" * 60)

    # Step 1: Check dependencies
    print("\n[1/5] Checking OpenTelemetry SDK availability...")
    try:
        import opentelemetry  # noqa: F401
        from opentelemetry.sdk.trace import TracerProvider  # noqa: F401
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: F401
        print("  ✓ opentelemetry-sdk is installed")
    except ImportError:
        print("  ✗ opentelemetry-sdk not found")
        print("    Install with: pip install opentelemetry-sdk opentelemetry-exporter-otlp")
        return False

    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter  # noqa: F401
        print("  ✓ OTLP gRPC exporter available")
        otlp_type = "grpc"
    except ImportError:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # noqa: F401
            print("  ✓ OTLP HTTP exporter available (gRPC not found)")
            otlp_type = "http"
        except ImportError:
            print("  ✗ No OTLP exporter found")
            print("    Install with: pip install opentelemetry-exporter-otlp")
            return False

    # Step 2: Build exporter via CC's bridge
    print("\n[2/5] Building OTLP exporter via cc.tracing.genai...")
    from cc.tracing.genai import build_otlp_exporter

    import os
    endpoint = os.environ.get("CC_OTLP_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        endpoint = "http://localhost:4317"
        print(f"  ⚠ No endpoint configured, using default: {endpoint}")
        print("    Set CC_OTLP_ENDPOINT or OTEL_EXPORTER_OTLP_ENDPOINT to override")

    exporter = build_otlp_exporter(endpoint=endpoint)
    if exporter is None:
        print("  ✗ build_otlp_exporter() returned None (dependency issue)")
        return False
    print(f"  ✓ OTLP exporter built successfully (type: {otlp_type})")

    # Step 3: Create synthetic spans
    print("\n[3/5] Creating synthetic gen_ai spans...")
    from cc.tracing.span import SpanContext

    spans = []

    # LLM call span
    llm_span = SpanContext(
        name="llm.stream",
        attributes={
            "model": "claude-sonnet-4-20250514",
            "input_tokens": 1500,
            "output_tokens": 350,
            "max_tokens": 16384,
            "stop_reason": "end_turn",
        },
    )
    llm_span.end_time = time.perf_counter()
    spans.append(llm_span)

    # Tool execution span
    tool_span = SpanContext(
        name="tool.execute",
        attributes={
            "tool_name": "read_file",
            "tool": "read_file",
            "duration_ms": 45.2,
        },
    )
    tool_span.end_time = time.perf_counter()
    spans.append(tool_span)

    # Compaction span
    compact_span = SpanContext(
        name="compact.auto",
        attributes={
            "model": "claude-sonnet-4-20250514",
            "input_tokens": 80000,
            "output_tokens": 2000,
            "messages_before": 50,
            "messages_after": 10,
        },
    )
    compact_span.end_time = time.perf_counter()
    spans.append(compact_span)

    print(f"  ✓ Created {len(spans)} synthetic spans")

    # Step 4: Export via GenAISpanExporter → OTLP bridge
    print("\n[4/5] Exporting spans via GenAI → OTLP pipeline...")
    from cc.tracing.genai import GenAISpanExporter

    genai_exporter = GenAISpanExporter(inner=exporter)

    errors = []
    for span in spans:
        try:
            genai_exporter.export(span)
        except Exception as e:
            errors.append(f"{span.name}: {e}")

    if errors:
        print(f"  ✗ {len(errors)} export error(s):")
        for err in errors:
            print(f"    - {err}")
        return False
    print(f"  ✓ All {len(spans)} spans exported without errors")

    # Step 5: Verify attributes were mapped
    print("\n[5/5] Verifying gen_ai attribute mapping...")
    # We can't verify collector receipt, but we can verify the mapping happened
    # by checking what GenAISpanExporter would produce
    from cc.tracing.genai import GEN_AI_ATTR_MAP

    test_attrs = {"model": "test", "input_tokens": 100, "tool_name": "bash"}
    mapped_keys = [GEN_AI_ATTR_MAP.get(k, k) for k in test_attrs]
    expected = ["gen_ai.request.model", "gen_ai.usage.input_tokens", "gen_ai.tool.name"]
    assert mapped_keys == expected, f"Mapping mismatch: {mapped_keys} != {expected}"
    print("  ✓ Attribute mapping verified (model → gen_ai.request.model, etc.)")

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION PASSED ✓")
    print("=" * 60)
    print(f"\nSpans were exported to {endpoint}")
    print("Check your collector/backend to confirm receipt.")
    print("\nTo view spans in Jaeger UI: http://localhost:16686")
    print("To view in Grafana Tempo: check your Tempo datasource")
    return True


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    success = verify_otlp_export()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
