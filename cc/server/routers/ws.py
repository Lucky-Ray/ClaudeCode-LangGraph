"""WebSocket router — /ws endpoint for bidirectional agent interaction.

Supports:
- Client sends {"type": "prompt", "message": "..."} to start a query
- Server streams HarnessEvent JSON frames back
- Client can send {"type": "interrupt_response", "value": "..."} mid-stream
- Client can send {"type": "cancel"} to abort current turn
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()
logger = logging.getLogger(__name__)


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Bidirectional WebSocket endpoint for agent interaction."""
    await websocket.accept()

    session_id = str(uuid.uuid4())
    logger.info("WebSocket connected: session=%s", session_id)

    from cc.transport.websocket import WebSocketTransport

    transport = WebSocketTransport(websocket, session_id=session_id)

    try:
        # Send session_started event
        from cc.events import HarnessEvent, EventKind

        await transport.send_event(
            HarnessEvent(
                kind=EventKind.SESSION_STARTED,
                payload={"session_id": session_id},
            )
        )

        # Main interaction loop
        while True:
            msg = await transport.receive_input()
            msg_type = msg.get("type", "prompt")

            if msg_type == "cancel":
                await transport.send_event(
                    HarnessEvent(kind=EventKind.SESSION_END, payload={"session_id": session_id})
                )
                break

            if msg_type == "prompt":
                user_message = msg.get("message", "")
                if not user_message:
                    await transport.send_event(
                        HarnessEvent.error("Empty message", is_recoverable=True)
                    )
                    continue

                # Run query and stream events
                await _run_query(websocket, transport, session_id, user_message)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception as e:
        logger.error("WebSocket error: session=%s, error=%s", session_id, e)
        try:
            await transport.send_event(HarnessEvent.error(str(e)))
        except Exception:
            pass
    finally:
        await transport.close()


async def _run_query(
    websocket: WebSocket,
    transport: Any,
    session_id: str,
    message: str,
) -> None:
    """Execute a query and stream events through the WebSocket transport.

    Uses the app state (graph + system prompt) similar to the SSE query endpoint.
    """
    from cc.events import HarnessEvent, EventKind

    app_state = getattr(websocket.app.state, "app_state", None)
    if app_state is None or app_state.graph is None:
        await transport.send_event(
            HarnessEvent.error("Server not initialized — no API key configured", is_recoverable=False)
        )
        return

    graph = app_state.graph
    system_prompt = app_state.system_prompt

    config = {"configurable": {"thread_id": session_id}}
    input_data = {
        "messages": [{"role": "user", "content": message}],
        "system_prompt": system_prompt,
    }

    try:
        async for event in graph.astream_events(input_data, config=config, version="v2"):
            kind = event.get("event", "")
            data = event.get("data", {})

            if kind == "on_chat_model_stream":
                chunk = data.get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    await transport.send_event(HarnessEvent.text_delta(chunk.content))

            elif kind == "on_tool_start":
                tool_name = event.get("name", "unknown")
                run_id = event.get("run_id", "")
                tool_input = data.get("input", {})
                await transport.send_event(
                    HarnessEvent.tool_start(tool_name, run_id, tool_input)
                )

            elif kind == "on_tool_end":
                run_id = event.get("run_id", "")
                output = data.get("output", "")
                content = str(output) if output else ""
                await transport.send_event(
                    HarnessEvent.tool_result(run_id, content)
                )

        # Turn complete
        await transport.send_event(
            HarnessEvent.turn_complete("end_turn")
        )

    except Exception as e:
        logger.error("Query execution error: %s", e)
        await transport.send_event(
            HarnessEvent.error(f"Query failed: {e}", is_recoverable=True)
        )
