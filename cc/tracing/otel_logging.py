"""Log bridge — routes cc.* logger output to Loki.

Two modes:
  1. OTLP mode: when an OTLP log collector (Alloy/OTel Collector) is
     available, sends via OTLP HTTP to the collector which forwards to Loki.
  2. Direct Loki push: sends JSON log entries directly to Loki's
     /loki/api/v1/push endpoint.

Local console/file logging is always preserved (handler is additive).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class LokiPushHandler(logging.Handler):
    """Logging handler that pushes records to Loki via HTTP push API."""

    def __init__(self, loki_url: str = "http://localhost:3100", labels: dict[str, str] | None = None) -> None:
        super().__init__()
        self._url = f"{loki_url.rstrip('/')}/loki/api/v1/push"
        self._labels = labels or {"service": "cc-agent", "job": "cc-agent"}

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            ts_ns = str(int(record.created * 1e9))
            payload = json.dumps({
                "streams": [{
                    "stream": {**self._labels, "level": record.levelname},
                    "values": [[ts_ns, msg]],
                }]
            })
            import urllib.request
            req = urllib.request.Request(
                self._url,
                data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception:
            pass


def setup_otel_logging(endpoint: str | None = None) -> bool:
    """Bridge cc.* logger output to a log backend.

    Returns True if setup succeeded, False if not available.
    Local logging is not disrupted — the handler is added alongside.
    """
    # Try direct Loki push first (simplest, no collector needed)
    loki_url = _detect_loki_endpoint(endpoint)
    if loki_url:
        handler = LokiPushHandler(loki_url=loki_url)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
        cc_logger = logging.getLogger("cc")
        cc_logger.addHandler(handler)
        logger.info("Loki log bridge activated (push to %s)", loki_url)
        return True

    # Try OTLP log export (needs collector like Alloy)
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.sdk._logs import LoggingHandler, LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    except ImportError:
        logger.debug("OTLP logging SDK not available, log shipping disabled")
        return False

    try:
        resource = Resource.create({"service.name": "cc-agent"})
        provider = LoggerProvider(resource=resource)
        log_endpoint = endpoint
        if log_endpoint and not log_endpoint.endswith("/v1/logs"):
            log_endpoint = log_endpoint.rstrip("/") + "/v1/logs"
        exporter = OTLPLogExporter(endpoint=log_endpoint) if log_endpoint else OTLPLogExporter()
        provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        set_logger_provider(provider)
        handler = LoggingHandler(logger_provider=provider)
        cc_logger = logging.getLogger("cc")
        cc_logger.addHandler(handler)
        logger.info("OTLP logging bridge activated")
        return True
    except Exception as e:
        logger.debug("OTLP log setup failed: %s", e)
        return False


def _detect_loki_endpoint(otlp_endpoint: str | None) -> str | None:
    """Try to detect Loki endpoint from OTLP endpoint or default."""
    import os

    # Explicit Loki URL
    loki_url = os.environ.get("CC_LOKI_URL")
    if loki_url:
        return loki_url

    # If OTLP endpoint points to localhost, assume Loki on same host :3100
    if otlp_endpoint and "localhost" in otlp_endpoint:
        # Replace the OTLP port with Loki port
        import re
        return re.sub(r":\d+", ":3100", otlp_endpoint)

    return None
