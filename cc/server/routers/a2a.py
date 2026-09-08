"""A2A (Agent-to-Agent) protocol router.

Implements the A2A task endpoints:
- POST /.a2a/task       — synchronous task execution
- POST /.a2a/task/stream — streaming task execution (SSE)

Based on: https://google.github.io/A2A/
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/.a2a/task")
async def a2a_task(request: Request) -> JSONResponse:
    """Execute an A2A task synchronously — returns complete response."""
    body = await request.json()

    from cc.transport.a2a_schema import Message, TaskRequest, TaskResponse, TaskStatus

    task_req = TaskRequest.from_dict(body)
    user_text = task_req.message.text

    if not user_text:
        return JSONResponse(
            status_code=400,
            content={"error": "message.parts must contain at least one text part"},
        )

    app_state = getattr(request.app.state, "app_state", None)
    if app_state is None or app_state.graph is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Agent not initialized — no API key configured"},
        )

    # Run the agent graph to completion
    from cc.transport.a2a import A2ATransport
    from cc.events import HarnessEvent, EventKind

    transport = A2ATransport(task_id=task_req.id)

    try:
        accumulated_text = await _run_agent_to_completion(app_state, user_text, task_req.id)
        response = TaskResponse(
            id=task_req.id,
            status=TaskStatus.COMPLETED,
            message=Message(
                role="agent",
                parts=[{"type": "text", "text": accumulated_text}],  # type: ignore[arg-type]
            ) if accumulated_text else None,
        )
        return JSONResponse(content=response.to_dict())

    except Exception as e:
        logger.error("A2A task failed: %s", e)
        response = TaskResponse(
            id=task_req.id,
            status=TaskStatus.FAILED,
            message=Message(
                role="agent",
                parts=[{"type": "text", "text": f"Error: {e}"}],  # type: ignore[arg-type]
            ),
        )
        return JSONResponse(status_code=500, content=response.to_dict())


@router.post("/.a2a/task/stream")
async def a2a_task_stream(request: Request) -> StreamingResponse:
    """Execute an A2A task with streaming SSE response."""
    body = await request.json()

    from cc.transport.a2a_schema import TaskRequest, TaskStatus

    task_req = TaskRequest.from_dict(body)
    user_text = task_req.message.text

    if not user_text:
        return StreamingResponse(
            content=iter([f"data: {json.dumps({'error': 'Empty message'})}\n\n"]),
            media_type="text/event-stream",
            status_code=400,
        )

    app_state = getattr(request.app.state, "app_state", None)
    if app_state is None or app_state.graph is None:
        return StreamingResponse(
            content=iter([f"data: {json.dumps({'error': 'Agent not initialized'})}\n\n"]),
            media_type="text/event-stream",
            status_code=503,
        )

    async def event_generator():
        from cc.transport.a2a import A2ATransport
        from cc.transport.a2a_schema import Message, Part, TaskStatusUpdate
        from cc.events import HarnessEvent, EventKind

        transport = A2ATransport(task_id=task_req.id)

        # Emit submitted status
        submitted = TaskStatusUpdate(status=TaskStatus.SUBMITTED)
        yield transport.to_sse_line(submitted)

        try:
            graph = app_state.graph
            config = {"configurable": {"thread_id": task_req.id}}
            input_data = {
                "messages": [{"role": "user", "content": user_text}],
                "system_prompt": app_state.system_prompt,
            }

            async for event in graph.astream_events(input_data, config=config, version="v2"):
                kind = event.get("event", "")
                data = event.get("data", {})

                harness_event: HarnessEvent | None = None

                if kind == "on_chat_model_stream":
                    chunk = data.get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        harness_event = HarnessEvent.text_delta(chunk.content)
                elif kind == "on_tool_start":
                    tool_name = event.get("name", "unknown")
                    run_id = event.get("run_id", "")
                    harness_event = HarnessEvent.tool_start(tool_name, run_id, data.get("input", {}))
                elif kind == "on_tool_end":
                    pass  # Tool results are internal

                if harness_event:
                    update = transport.map_event(harness_event)
                    if update:
                        yield transport.to_sse_line(update)

            # Final completion
            turn_complete = HarnessEvent.turn_complete("end_turn")
            final_update = transport.map_event(turn_complete)
            if final_update:
                yield transport.to_sse_line(final_update)

        except Exception as e:
            logger.error("A2A stream error: %s", e)
            error_event = HarnessEvent.error(str(e))
            error_update = transport.map_event(error_event)
            if error_update:
                yield transport.to_sse_line(error_update)

    return StreamingResponse(
        content=event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _run_agent_to_completion(app_state: Any, user_text: str, task_id: str) -> str:
    """Run the agent graph and return the accumulated text response."""
    graph = app_state.graph
    config = {"configurable": {"thread_id": task_id}}
    input_data = {
        "messages": [{"role": "user", "content": user_text}],
        "system_prompt": app_state.system_prompt,
    }

    accumulated: list[str] = []
    async for event in graph.astream_events(input_data, config=config, version="v2"):
        kind = event.get("event", "")
        data = event.get("data", {})
        if kind == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk and hasattr(chunk, "content") and chunk.content:
                accumulated.append(chunk.content)

    return "".join(accumulated)
