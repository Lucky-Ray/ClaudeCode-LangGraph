"""Server middleware for request tracing, observability, and user identification.

Adds tracing span + request ID + user context to each HTTP request.
UserIdMiddleware extracts X-User-Id header and injects it into ExecutionContext
for multi-tenant scope isolation (Batch 32).
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)


class UserIdMiddleware(BaseHTTPMiddleware):
    """Extract X-User-Id header and inject into ExecutionContext.

    Header missing → use cfg.user_id fallback (single-tenant).
    Header present → override per-request (multi-tenant).
    """

    def __init__(self, app: Any, default_user_id: str = "") -> None:
        super().__init__(app)
        self._default_user_id = default_user_id

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        user_id = request.headers.get("X-User-Id") or self._default_user_id

        # Inject into ExecutionContext
        from cc.context import get_context, ExecutionContext, set_context
        ctx = get_context()
        if ctx is not None:
            new_ctx = ctx.with_updates(user_id=user_id)
            set_context(new_ctx)
        else:
            set_context(ExecutionContext(mode="server", user_id=user_id))

        response = await call_next(request)
        return response


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """Add tracing span + request ID + trace_id to each HTTP request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        trace_id = request.headers.get("X-Trace-ID") or str(uuid.uuid4())
        start = time.perf_counter()

        # Inject trace_id + request_id into execution context so nodes can access them
        from cc.context import get_context, ExecutionContext, set_context

        ctx = get_context()
        if ctx is not None:
            new_ctx = ctx.with_updates(request_id=request_id)
            new_ctx.trace_id = trace_id
            set_context(new_ctx)

        response = await call_next(request)

        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Duration-Ms"] = f"{duration_ms:.0f}"

        # Emit tracing span
        from cc.tracing import trace_span

        async with trace_span(
            "cc.request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            request_id=request_id,
            trace_id=trace_id,
        ) as span:
            span.set_attribute("duration_ms", duration_ms)

        return response
