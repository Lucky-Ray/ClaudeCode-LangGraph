"""TransportProfile — protocol-dispatch architecture for CC harness.

Inspired by NooS TransportProfile(ABC) four-step pipeline design.
Each transport protocol (generic/SSE, CLI, WebSocket, A2A, MCP, Embedded)
is a concrete Profile class that implements:
  - build_context: parse incoming request into InvocationContext
  - build_stream: execute handler and yield events
  - render_response: convert event stream to protocol-native response
  - validate_event: check handler output matches this protocol's contract

Adding a new protocol requires only: implement ABC → register in TransportRegistry.
No changes to app.py routing or existing profiles.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from cc.events import HarnessEvent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable
    from fastapi import Request
    from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ContextBuildResult:
    """Result of build_context — either a valid context or an error response."""

    context: dict[str, Any] | None = None
    session_id: str | None = None
    error_response: Any | None = None  # JSONResponse when request is invalid


class TransportProfile(ABC):
    """Protocol adapter base class: context → event stream → render → validate.

    Each Profile encapsulates the full lifecycle of one protocol:
    1. build_context: parse HTTP request / CLI input / WS message into context dict
    2. build_stream: run the agent handler and yield HarnessEvent instances
    3. render_response: convert event stream into protocol-native output
       (SSE frames, JSON response, CLI text, WS frames, etc.)
    4. validate_event: check that handler output conforms to this protocol's schema
    """

    kind: str = ""
    force_sse: bool = False
    is_builtin: bool = False

    @abstractmethod
    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        """Parse incoming request into invocation context.

        Args:
            request: Protocol-specific request object (FastAPI Request,
                      CLI args dict, WS message dict, etc.)
            body: Request body / payload dict.

        Returns:
            ContextBuildResult with context dict and session_id,
            or error_response for invalid requests.
        """

    @abstractmethod
    async def build_stream(
        self,
        ctx: dict[str, Any],
        handler: Any,
    ) -> AsyncGenerator[HarnessEvent, None]:
        """Execute handler and yield HarnessEvent instances.

        Args:
            ctx: Invocation context dict from build_context.
            handler: The agent handler function (async generator).

        Yields:
            HarnessEvent instances for consumption by render_response.
        """

    @abstractmethod
    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Convert event stream into protocol-native response.

        Args:
            events: HarnessEvent stream from build_stream.
            request: Original request object.
            ctx: Invocation context dict.
            session_id: Optional session identifier.

        Returns:
            Protocol-native response (StreamingResponse, JSONResponse,
            None for CLI, etc.)
        """

    @abstractmethod
    def validate_event(self, event: HarnessEvent) -> None:
        """Check that a handler event conforms to this protocol's contract.

        Raises TypeError if the event is not valid for this transport kind.
        """


class BaseInvokerTransportProfile(TransportProfile):
    """Base class for profiles that delegate streaming to a handler invoker.

    build_stream simply calls handler and yields events — no special
    protocol-specific streaming logic needed.
    """

    async def build_stream(
        self,
        ctx: dict[str, Any],
        handler: Any,
    ) -> AsyncGenerator[HarnessEvent, None]:
        del ctx
        async for event in handler:
            yield event


class TransportRegistry:
    """Registry for TransportProfile instances — protocol-dispatch core.

    Each profile is registered by its `kind` string. The app uses the
    registry to find the right profile for a given endpoint kind,
    instead of hard-coded if/else branches.
    """

    def __init__(self) -> None:
        self._profiles: dict[str, TransportProfile] = {}

    def register(self, profile: TransportProfile, *, external: bool = False) -> None:
        """Register a transport profile by its kind.

        Args:
            profile: TransportProfile instance to register.
            external: If True, cannot override built-in profiles.

        Raises:
            ValueError: On duplicate kind or override attempt.
            TypeError: If profile is not a TransportProfile instance.
        """
        self._validate_profile(profile)

        existing = self._profiles.get(profile.kind)
        if existing is not None:
            if existing.is_builtin and external:
                raise ValueError(f"cannot override built-in transport kind: {profile.kind}")
            raise ValueError(f"duplicate transport kind: {profile.kind}")

        self._profiles[profile.kind] = profile

    def extend(
        self,
        profiles: Iterable[TransportProfile],
        *,
        external: bool = False,
    ) -> None:
        """Register multiple profiles at once."""
        for profile in profiles:
            self.register(profile, external=external)

    def get(self, kind: str) -> TransportProfile:
        """Get a profile by kind string.

        Raises ValueError if kind is not registered.
        """
        profile = self._profiles.get(kind)
        if profile is None:
            raise ValueError(f"unknown transport kind: {kind}")
        return profile

    def list_kinds(self) -> list[str]:
        """Return all registered kind strings."""
        return sorted(self._profiles.keys())

    @staticmethod
    def _validate_profile(profile: TransportProfile) -> None:
        if not isinstance(profile, TransportProfile):
            raise TypeError("transport profile must be a TransportProfile instance")
        if not isinstance(profile.kind, str) or not profile.kind.strip():
            raise ValueError("transport profile kind must be a non-empty string")
        if not isinstance(profile.force_sse, bool):
            raise TypeError(f"profile {profile.kind!r} has invalid force_sse; expected bool")
        if not isinstance(profile.is_builtin, bool):
            raise TypeError(f"profile {profile.kind!r} has invalid is_builtin; expected bool")


def build_default_transport_registry() -> TransportRegistry:
    """Build the default registry with all built-in transport profiles."""
    registry = TransportRegistry()
    registry.extend([
        GenericTransportProfile(),
        CliTransportProfile(),
        WebSocketTransportProfile(),
        A2ATransportProfile(),
        McpTransportProfile(),
        EmbeddedTransportProfile(),
    ])
    return registry


# --- Built-in Transport Profile implementations ---


class GenericTransportProfile(BaseInvokerTransportProfile):
    """Generic REST + SSE transport (the default web API).

    Handles both JSON responses and SSE streaming for web clients.
    Matches NooS GenericTransportProfile behavior:
    - SSE mode: structured SSE frames with heartbeat ping
    - JSON mode: collect events → extract result → return JSONResponse
    """

    kind = "generic"
    force_sse = False
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        del request

        session_id = body.get("session_id") if isinstance(body, dict) else None
        task_id = body.get("task_id") if isinstance(body, dict) else None
        message = body.get("message") if isinstance(body, dict) else None

        return ContextBuildResult(
            context={
                "session_id": session_id,
                "task_id": task_id,
                "message": message,
            },
            session_id=session_id,
        )

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Render events as SSE stream or JSON response."""
        del request

        # SSE streaming mode — default for web clients
        from cc.transport.sse import event_stream_to_sse
        return event_stream_to_sse(events)

    def validate_event(self, event: HarnessEvent) -> None:
        # Generic profile accepts all HarnessEvent types
        if not isinstance(event, HarnessEvent):
            raise TypeError(
                f"Generic endpoint yields must be HarnessEvent. Got: {type(event)!r}"
            )


class CliTransportProfile(BaseInvokerTransportProfile):
    """CLI terminal transport — renders events with Rich."""

    kind = "cli"
    force_sse = False
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        # CLI context: message is the user prompt
        return ContextBuildResult(
            context={"message": body if isinstance(body, str) else str(body)},
            session_id=None,
        )

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Render events to terminal via CliTransport."""
        from cc.transport.cli import CliTransport
        cli = CliTransport()
        async for event in events:
            cli.handle_event(event)
        return None  # CLI renders directly, no HTTP response

    def validate_event(self, event: HarnessEvent) -> None:
        if not isinstance(event, HarnessEvent):
            raise TypeError(f"CLI endpoint yields must be HarnessEvent. Got: {type(event)!r}")


class WebSocketTransportProfile(TransportProfile):
    """WebSocket bidirectional transport profile."""

    kind = "websocket"
    force_sse = False
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        # WebSocket: body is the parsed client message dict
        session_id = body.get("session_id") if isinstance(body, dict) else None
        return ContextBuildResult(
            context=body if isinstance(body, dict) else {"message": str(body)},
            session_id=session_id,
        )

    async def build_stream(
        self,
        ctx: dict[str, Any],
        handler: Any,
    ) -> AsyncGenerator[HarnessEvent, None]:
        del ctx
        async for event in handler:
            yield event

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Render events as WebSocket JSON frames."""
        ws = request  # WebSocketLike object
        import json
        from cc.transport.websocket import WebSocketLike

        if not isinstance(ws, WebSocketLike) and not hasattr(ws, "send_text"):
            raise TypeError("WebSocket transport requires a WebSocketLike object as request")

        async for event in events:
            payload = json.dumps(event.to_dict(), ensure_ascii=False)
            await ws.send_text(payload)
        return None

    def validate_event(self, event: HarnessEvent) -> None:
        if not isinstance(event, HarnessEvent):
            raise TypeError(f"WebSocket endpoint yields must be HarnessEvent. Got: {type(event)!r}")


class A2ATransportProfile(TransportProfile):
    """A2A protocol transport — maps events to A2A TaskStatusUpdate stream.

    A2A endpoints are handled differently: the Task status machine,
    JSON-RPC routing, and AgentCard discovery are managed by the
    a2a_schema / a2a.py modules. This Profile wraps that logic
    into the four-step pipeline pattern.
    """

    kind = "a2a"
    force_sse = True
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        # A2A context: body is the A2A TaskRequest
        task_id = body.get("id") if isinstance(body, dict) else None
        message_parts = body.get("message", {}) if isinstance(body, dict) else {}
        return ContextBuildResult(
            context={
                "task_id": task_id,
                "message_parts": message_parts,
            },
            session_id=task_id,
        )

    async def build_stream(
        self,
        ctx: dict[str, Any],
        handler: Any,
    ) -> AsyncGenerator[HarnessEvent, None]:
        del ctx
        async for event in handler:
            yield event

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Render events as A2A SSE stream via A2ATransport."""
        from cc.transport.a2a import A2ATransport

        task_id = ctx.get("task_id") or session_id or "unknown"
        a2a = A2ATransport(task_id=task_id)

        async for event in events:
            update = a2a.map_event(event)
            if update:
                yield a2a.to_sse_line(update)

        # Final response
        final = a2a.get_final_response()
        import json
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"

    def validate_event(self, event: HarnessEvent) -> None:
        if not isinstance(event, HarnessEvent):
            raise TypeError(f"A2A endpoint yields must be HarnessEvent. Got: {type(event)!r}")


class McpTransportProfile(TransportProfile):
    """MCP Server transport — exposes tools via stdio MCP protocol."""

    kind = "mcp"
    force_sse = False
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        # MCP context: body is the MCP protocol message
        return ContextBuildResult(
            context=body if isinstance(body, dict) else {},
            session_id=None,
        )

    async def build_stream(
        self,
        ctx: dict[str, Any],
        handler: Any,
    ) -> AsyncGenerator[HarnessEvent, None]:
        # MCP is not event-stream based; it's request/response
        # This profile exists for registry completeness
        del ctx, handler
        return
        yield  # make this an async generator

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        # MCP renders via its own stdio protocol, not through this pipeline
        return None

    def validate_event(self, event: HarnessEvent) -> None:
        if not isinstance(event, HarnessEvent):
            raise TypeError(f"MCP endpoint yields must be HarnessEvent. Got: {type(event)!r}")


class EmbeddedTransportProfile(BaseInvokerTransportProfile):
    """Embedded SDK transport — in-process async queue, no HTTP."""

    kind = "embedded"
    force_sse = False
    is_builtin = True

    async def build_context(
        self,
        request: Any,
        body: Any,
    ) -> ContextBuildResult:
        # Embedded context: request is the user message string
        return ContextBuildResult(
            context={"message": str(request)},
            session_id=None,
        )

    async def render_response(
        self,
        events: AsyncGenerator[HarnessEvent, None],
        *,
        request: Any,
        ctx: dict[str, Any],
        session_id: str | None = None,
    ) -> Any:
        """Return the raw event stream — caller consumes directly."""
        return events  # Embedded callers consume the AsyncGenerator directly

    def validate_event(self, event: HarnessEvent) -> None:
        if not isinstance(event, HarnessEvent):
            raise TypeError(f"Embedded endpoint yields must be HarnessEvent. Got: {type(event)!r}")


__all__ = [
    "A2ATransportProfile",
    "BaseInvokerTransportProfile",
    "CliTransportProfile",
    "ContextBuildResult",
    "EmbeddedTransportProfile",
    "GenericTransportProfile",
    "McpTransportProfile",
    "TransportProfile",
    "TransportRegistry",
    "WebSocketTransportProfile",
    "build_default_transport_registry",
]