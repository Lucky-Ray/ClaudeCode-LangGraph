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

from cc.core.events import QueryEvent
from cc.langgraph.adapters import from_lc_messages
from cc.langgraph.stream_bridge import stream_graph_events
from cc.hitl import extract_pending_interrupt_question
from cc.server.dependencies import AppState, get_app_state
from cc.server.models import InterruptStatus, QueryRequest, ResumeRequest
from cc.server.sse import event_stream_to_sse
from cc.server.session_manager import SessionManager
from cc.server.session_recording import create_session_recorder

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
    if not req.regenerate:
        mgr.record_history(req.session_id, req.message)
    initial_state = mgr.build_initial_state(
        req.session_id, req.message, regenerate=req.regenerate,
    )
    config = mgr.build_config(req.session_id, fresh=True)

    # Track the final graph state for saving
    final_messages: list[Any] = []

    # Session recording
    recorder = create_session_recorder(state.session_recording_mode)
    if recorder.is_recording():
        recorder.record_user_input(req.message, session_id=req.session_id)

    async def event_generator() -> AsyncIterator[str]:
        event_count = 0
        try:
            logger.info("Starting stream for session %s, thread_id=%s", req.session_id, config["configurable"]["thread_id"])
            async for query_event in stream_graph_events(state.graph, initial_state, config, final_messages=final_messages):
                # Record event for session recording
                if recorder.is_recording():
                    recorder.record_query_event(req.session_id, query_event)
                # Convert to SSE frame
                async for sse_frame in event_stream_to_sse(_single_event(query_event)):
                    event_count += 1
                    yield sse_frame
        except Exception as e:
            logger.error("Stream error for session %s after %d events: %s", req.session_id, event_count, e)
            import json

            yield f"event: error_event\ndata: {json.dumps({'message': str(e), 'is_recoverable': False}, ensure_ascii=False)}\n\n"

        logger.info("Stream completed for session %s: %d events", req.session_id, event_count)

        # Auto-save session after stream completes
        _save_after_stream(state, config, mgr, req.session_id, initial_state, final_messages=final_messages)

        # Close recording file for this session
        recorder.close_session(req.session_id)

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
    """Resume a graph that was interrupted by AskUserQuestionTool."""
    _require_api_key(state)
    from langgraph.types import Command

    mgr = SessionManager(state)
    config = mgr.build_config(req.session_id, fresh=False)
    final_messages: list[Any] = []

    # Session recording for resume (record user's answer)
    recorder = create_session_recorder(state.session_recording_mode)
    if recorder.is_recording():
        recorder.record_user_input(req.answer, session_id=req.session_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for query_event in stream_graph_events(
                state.graph,
                input_data=Command(resume=req.answer),
                config=config,
                final_messages=final_messages,
            ):
                if recorder.is_recording():
                    recorder.record_query_event(req.session_id, query_event)
                async for sse_frame in event_stream_to_sse(_single_event(query_event)):
                    yield sse_frame
        except Exception as e:
            logger.error("Resume stream error: %s", e)
            import json

            yield f"event: error_event\ndata: {json.dumps({'message': str(e), 'is_recoverable': False}, ensure_ascii=False)}\n\n"

        _save_after_stream(state, config, mgr, req.session_id, final_messages=final_messages)
        recorder.close_session(req.session_id)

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
    """Check if a session's graph is interrupted (pending human input)."""
    mgr = SessionManager(state)
    config = mgr.build_config(session_id, fresh=False)
    graph_state = state.graph.get_state(config)
    question = extract_pending_interrupt_question(graph_state)
    return InterruptStatus(interrupted=question is not None, question=question)


def _save_after_stream(
    state: AppState,
    config: dict[str, Any],
    mgr: SessionManager,
    session_id: str,
    initial_state: dict[str, Any] | None = None,
    final_messages: list[Any] | None = None,
) -> None:
    """Save session after a stream completes.

    Constructs the complete message list from initial_state (prior messages
    + new HumanMessage) plus final_messages (AIMessage responses captured
    during streaming). This avoids relying on get_state() which returns
    merged checkpoint state that can contain duplicates.
    """
    try:
        all_lc_messages: list[Any] = []

        # Start with initial state messages (prior conversation + new HumanMessage)
        if initial_state and "messages" in initial_state:
            all_lc_messages.extend(initial_state["messages"])

        # Append captured AIMessage responses from the stream
        if final_messages:
            all_lc_messages.extend(final_messages)

        if all_lc_messages:
            logger.info("Saving session %s: %d messages (%d initial + %d captured)",
                        session_id, len(all_lc_messages),
                        len(initial_state.get("messages", [])) if initial_state else 0,
                        len(final_messages) if final_messages else 0)
            internal_msgs = from_lc_messages(all_lc_messages)
            mgr.save_session(session_id, internal_msgs)
            return

        # Fallback: try checkpointer if we have no captured messages
        graph_state = state.graph.get_state(config)
        if graph_state and graph_state.values:
            lc_msgs = graph_state.values.get("messages", [])
            if lc_msgs:
                logger.info("Saving session %s: %d messages from checkpointer (fallback)", session_id, len(lc_msgs))
                internal_msgs = from_lc_messages(lc_msgs)
                mgr.save_session(session_id, internal_msgs)
                return

        logger.warning("No state to save for session %s", session_id)
    except Exception as e:
        logger.warning("Failed to save session %s: %s", session_id, e)
