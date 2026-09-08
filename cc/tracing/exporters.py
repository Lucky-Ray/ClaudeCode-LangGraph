"""Span exporters for cc.tracing.

Exporters receive completed SpanContext objects and output them
to various destinations (console, file, future: OTLP).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import TextIO

from cc.tracing.span import SpanContext, SpanExporter

logger = logging.getLogger(__name__)


class ConsoleExporter(SpanExporter):
    """Print spans to stderr in a human-readable format.

    Useful for development / debugging. Example output:
        [TRACE] llm.call  model=claude-sonnet-4  duration=1523ms  tokens=3200
    """

    def __init__(self, output: TextIO | None = None, min_duration_ms: float = 0) -> None:
        self._output = output or sys.stderr
        self._min_duration_ms = min_duration_ms

    def export(self, span: SpanContext) -> None:
        if span.duration_ms < self._min_duration_ms:
            return

        attrs = "  ".join(f"{k}={v}" for k, v in span.attributes.items())
        error_part = f"  ERROR={span.error}" if span.error else ""
        line = f"[TRACE] {span.name}  {attrs}  duration={span.duration_ms:.0f}ms{error_part}\n"
        self._output.write(line)


class FileExporter(SpanExporter):
    """Write spans as JSONL to a file. One JSON object per line.

    Useful for post-hoc analysis and building dashboards.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, span: SpanContext) -> None:
        record = {
            "name": span.name,
            "duration_ms": round(span.duration_ms, 2),
            "attributes": span.attributes,
            "start_time": span.start_time,
        }
        if span.error:
            record["error"] = span.error

        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class FilterExporter(SpanExporter):
    """Wrap another exporter with a name prefix filter.

    Example: Only export LLM spans to file:
        FilterExporter(FileExporter("llm.jsonl"), prefixes=["llm."])
    """

    def __init__(self, inner: SpanExporter, prefixes: list[str]) -> None:
        self._inner = inner
        self._prefixes = prefixes

    def export(self, span: SpanContext) -> None:
        if any(span.name.startswith(p) for p in self._prefixes):
            self._inner.export(span)
