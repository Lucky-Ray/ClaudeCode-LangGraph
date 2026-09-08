"""Structured logging configuration for the CC harness.

Provides:
- JSON formatter for production (machine-parseable logs)
- Human-readable formatter for development
- Trace ID correlation (when tracing is active)

Usage:
    from cc.logging_config import setup_logging, JsonFormatter

    setup_logging(format="json", level="INFO")
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Literal


class JsonFormatter(logging.Formatter):
    """JSON log formatter — one JSON object per log line.

    Includes: timestamp, level, logger name, message, and any extras.
    Compatible with structured log aggregators (ELK, Loki, CloudWatch).
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, object] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        if record.exc_info and record.exc_info[1]:
            log_entry["error"] = str(record.exc_info[1])
            log_entry["error_type"] = type(record.exc_info[1]).__name__

        # Include extra fields (set via logger.info("msg", extra={...}))
        for key in ("trace_id", "session_id", "request_id", "tool_name", "model", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        # Auto-attach execution context if available
        try:
            from cc.context import get_context
            ctx = get_context()
            if ctx is not None:
                if ctx.session_id and "session_id" not in log_entry:
                    log_entry["session_id"] = ctx.session_id
                if ctx.request_id and "request_id" not in log_entry:
                    log_entry["request_id"] = ctx.request_id
                if ctx.mode:
                    log_entry.setdefault("mode", ctx.mode)
        except ImportError:
            pass

        return json.dumps(log_entry, ensure_ascii=False, default=str)


class CompactFormatter(logging.Formatter):
    """Compact human-readable formatter for development.

    Format: HH:MM:SS LEVEL logger: message
    """

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s [%(levelname).1s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )


def setup_logging(
    format: Literal["json", "compact", "default"] = "compact",
    level: str = "WARNING",
    module_levels: dict[str, str] | None = None,
) -> None:
    """Configure logging for the CC application.

    Args:
        format: Log format style
        level: Root log level
        module_levels: Per-module overrides, e.g. {"cc.api": "DEBUG"}
    """
    root = logging.getLogger()

    # Clear existing handlers
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stderr)

    if format == "json":
        handler.setFormatter(JsonFormatter())
    elif format == "compact":
        handler.setFormatter(CompactFormatter())
    # else: use default Python formatting

    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.WARNING))

    # Apply module-level overrides
    if module_levels:
        for module, lvl in module_levels.items():
            logging.getLogger(module).setLevel(getattr(logging, lvl.upper(), logging.DEBUG))
