"""WebSocket transport — bidirectional event streaming.

Unlike SSE (server-push only), WebSocket supports full-duplex communication,
enabling HITL interactions mid-stream (client can send input while agent streams).

The transport wraps a WebSocket connection and implements EventTransport for
outbound events, plus provides ``receive_input()`` for inbound client messages.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol, runtime_checkable

from cc.events import HarnessEvent

logger = logging.getLogger(__name__)


@runtime_checkable
class WebSocketLike(Protocol):
    """Minimal WebSocket protocol (compatible with FastAPI/Starlette)."""

    async def send_text(self, data: str) -> None: ...
    async def receive_text(self) -> str: ...
    async def close(self, code: int = 1000, reason: str = "") -> None: ...


class WebSocketTransport:
    """Bidirectional event transport over WebSocket.

    Outbound: HarnessEvent → JSON text frame.
    Inbound: JSON text frame → parsed dict (prompt / interrupt response / cancel).
    """

    def __init__(self, ws: WebSocketLike, session_id: str | None = None) -> None:
        self._ws = ws
        self._session_id = session_id
        self._closed = False

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def handle_event(self, event: HarnessEvent) -> None:
        """Synchronous interface — schedule async send (for Protocol compat)."""
        import asyncio

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.send_event(event))
        except RuntimeError:
            logger.debug("No event loop — dropping event %s", event.kind)

    async def send_event(self, event: HarnessEvent) -> None:
        """Send a HarnessEvent as a JSON text frame."""
        if self._closed:
            return
        try:
            payload = json.dumps(event.to_dict(), ensure_ascii=False)
            await self._ws.send_text(payload)
        except Exception as e:
            logger.warning("WebSocket send failed: %s", e)
            self._closed = True

    async def receive_input(self) -> dict[str, Any]:
        """Wait for a client message and return parsed JSON.

        Expected client message formats:
        - {"type": "prompt", "message": "..."}
        - {"type": "interrupt_response", "value": "..."}
        - {"type": "cancel"}
        """
        raw = await self._ws.receive_text()
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                msg = {"type": "prompt", "message": str(msg)}
        except (json.JSONDecodeError, TypeError):
            msg = {"type": "prompt", "message": raw}
        return msg

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the WebSocket connection."""
        if not self._closed:
            self._closed = True
            try:
                await self._ws.close(code, reason)
            except Exception:
                pass
