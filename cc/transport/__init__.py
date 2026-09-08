"""Transport abstractions for delivering harness events.

Transports consume protocol-agnostic HarnessEvent objects and render/serialize
them for a specific surface such as CLI, SSE, WebSocket, A2A, MCP, or Embedded.

Two-level architecture:
- Low level: individual transport modules (cli, sse, websocket, a2a, embedded)
  provide direct rendering/serialization functions.
- High level: TransportProfile ABC + TransportRegistry provide protocol-dispatch
  architecture inspired by NooS — each protocol is a Profile class implementing
  build_context / build_stream / render_response / validate_event.
"""

from cc.transport.base import EventTransport
from cc.transport.cli import CliTransport
from cc.transport.profile import (
    A2ATransportProfile,
    BaseInvokerTransportProfile,
    CliTransportProfile,
    ContextBuildResult,
    EmbeddedTransportProfile,
    GenericTransportProfile,
    McpTransportProfile,
    TransportProfile,
    TransportRegistry,
    WebSocketTransportProfile,
    build_default_transport_registry,
)
from cc.transport.sse import event_stream_to_sse, event_to_sse

__all__ = [
    "A2ATransportProfile",
    "BaseInvokerTransportProfile",
    "CliTransport",
    "CliTransportProfile",
    "ContextBuildResult",
    "EmbeddedTransportProfile",
    "EventTransport",
    "GenericTransportProfile",
    "McpTransportProfile",
    "TransportProfile",
    "TransportRegistry",
    "WebSocketTransportProfile",
    "build_default_transport_registry",
    "event_stream_to_sse",
    "event_to_sse",
]
