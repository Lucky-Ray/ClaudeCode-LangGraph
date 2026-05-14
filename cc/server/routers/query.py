"""Query streaming and human-in-the-loop endpoints.

Endpoints:
    POST /stream              Start an agent query (returns SSE stream)
    POST /resume              Resume an interrupted graph (returns SSE stream)
    GET  /status/{session_id} Check if session has a pending interrupt
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from cc.langgraph.adapters import from_lc_messages
from cc.langgraph.stream_bridge import stream_graph_events
from cc.server.dependencies import AppState, get_app_state
from cc.server.models import InterruptStatus, QueryRequest, ResumeRequest
from cc.server.sse import event_stream_to_sse
from cc.server.session_manager import SessionManager

logger = logging.getLogger(__name__)

router = APIRouter()


async def _single_event(event: QueryEvent) -> AsyncIterator[QueryEvent]:
    """Wrap a single event as an async generator for event_stream_to_sse()."""
    yield event


def _require_api_key(state: AppState) -> None:
    """Raise 503 if no API key is configured."""
    if not state.api_key or not state.graph:
        raise HTTPException(
            status_code=503,
            detail="No API key configured. Set it via POST /api/config or the Settings panel.",
        )


@router.post("/stream")
async def stream_query(
    req: QueryRequest,
    state: AppState = Depends(get_app_state),
) -> StreamingResponse:
    """Start a streaming agent query.

    Accepts a session ID and user message. Returns an SSE stream of
    QueryEvent instances (text_delta, tool_use_start, etc.).
    After the stream completes, the session is auto-saved.
    """
    _require_api_key(state)
    mgr = SessionManager(state)
    mgr.record_history(req.session_id, req.message)
    initial_state = mgr.build_initial_state(req.session_id, req.message)
    config = mgr.build_config(req.session_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for sse_frame in event_stream_to_sse(
                stream_graph_events(state.graph, initial_state, config),
            ):
                yield sse_frame
        except Exception as e:
            logger.error("Stream error: %s", e)
            from cc.core.events import ErrorEvent

            err = ErrorEvent(message=str(e), is_recoverable=False)
            frame = {"type": "error_event", "data": {"message": str(e), "is_recoverable": False}}
            import json

            yield f"event: error_event\ndata: {json.dumps(frame['data'], ensure_ascii=False)}\n\n"

        # Auto-save session after stream completes
        _save_graph_state(state, config, mgr, req.session_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/resume")
async def resume_query(
    req: ResumeRequest,
    state: AppState = Depends(get_app_state),
) -> StreamingResponse:
    """Resume a graph that was interrupted by AskUserQuestionTool.

    Accepts the session ID and the user's answer. Returns an SSE stream
    continuing from where the graph left off.
    """
    _require_api_key(state)
    from langgraph.types import Command

    mgr = SessionManager(state)
    config = mgr.build_config(req.session_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for sse_frame in event_stream_to_sse(
                stream_graph_events(
                    state.graph,
                    input_data=Command(resume=req.answer),
                    config=config,
                ),
            ):
                yield sse_frame
        except Exception as e:
            logger.error("Resume stream error: %s", e)
            import json

            yield f"event: error_event\ndata: {json.dumps({'message': str(e), 'is_recoverable': False}, ensure_ascii=False)}\n\n"

        # Auto-save session after resume completes
        _save_graph_state(state, config, mgr, req.session_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/status/{session_id}", response_model=InterruptStatus)
async def query_status(
    session_id: str,
    state: AppState = Depends(get_app_state),
) -> InterruptStatus:
    """Check if a session's graph is interrupted (pending human input).

    Returns whether the graph is paused and, if so, the question text
    from the AskUserQuestionTool interrupt.
    """
    mgr = SessionManager(state)
    config = mgr.build_config(session_id)
    graph_state = state.graph.get_state(config)

    if not graph_state or not graph_state.next:
        return InterruptStatus(interrupted=False, question=None)

    # Graph is paused — check for interrupt info
    question = None
    tasks = graph_state.tasks
    for task in tasks:
        if hasattr(task, "interrupts") and task.interrupts:
            for intr in task.interrupts:
                if isinstance(intr.value, dict) and intr.value.get("type") == "ask_user":
                    question = intr.value.get("question", "")

    return InterruptStatus(interrupted=True, question=question)


def _save_graph_state(
    state: AppState,
    config: dict[str, Any],
    mgr: SessionManager,
    session_id: str,
) -> None:
    """Save session from the final graph state after a stream completes."""
    try:
        graph_state = state.graph.get_state(config)
        if graph_state and graph_state.values:
            lc_msgs = graph_state.values.get("messages", [])
            internal_msgs = from_lc_messages(lc_msgs)
            mgr.save_session(session_id, internal_msgs)
    except Exception as e:
        logger.warning("Failed to save session %s: %s", session_id, e)
