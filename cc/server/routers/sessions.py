"""Session CRUD endpoints.

Endpoints:
    GET  /           List all sessions
    POST /           Create a new session
    GET  /{id}       Get session messages
    DELETE /{id}     Delete a session
"""

from __future__ import annotations

import json
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException

from cc.models.messages import UserMessage
from cc.server.dependencies import AppState, get_app_state
from cc.server.models import SessionInfo, SessionListResponse, SessionMessagesResponse
from cc.server.session_manager import SessionManager
from cc.session.jsonl_backend import _message_to_record

router = APIRouter()


def _extract_title(msgs: list | None) -> str | None:
    """Extract a short title from the first user message."""
    if not msgs:
        return None
    for msg in msgs:
        if not isinstance(msg, UserMessage):
            continue
        text = ""
        if isinstance(msg.content, str):
            text = msg.content
        elif isinstance(msg.content, list):
            for block in msg.content:
                if hasattr(block, "text"):
                    text = block.text
                    break
        if text:
            title = text.replace("\n", " ").strip()[:30]
            return title if len(title) < len(text.replace("\n", " ").strip()) else title
    return None


@router.get("", response_model=SessionListResponse)
async def list_sessions_endpoint(state: AppState = Depends(get_app_state)) -> SessionListResponse:
    """List all available conversation sessions (newest first)."""
    mgr = SessionManager(state)
    session_ids = mgr.list_sessions()
    sessions = []
    for sid in session_ids:
        msgs = mgr.get_session(sid)
        sessions.append(SessionInfo(
            id=sid,
            message_count=len(msgs) if msgs else 0,
            title=_extract_title(msgs),
        ))
    return SessionListResponse(sessions=sessions)


@router.post("", response_model=SessionInfo)
async def create_session(state: AppState = Depends(get_app_state)) -> SessionInfo:
    """Create a new empty session and return its ID."""
    session_id = str(uuid4())[:8]
    # Save an empty session file so it appears in the listing
    from cc.session.storage import save_session

    save_session(session_id, [])
    return SessionInfo(id=session_id, message_count=0)


@router.get("/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(
    session_id: str,
    state: AppState = Depends(get_app_state),
) -> SessionMessagesResponse:
    """Get all messages in a session."""
    mgr = SessionManager(state)
    msgs = mgr.get_session(session_id)
    if msgs is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    serialized = [_message_to_record(m) for m in msgs]
    return SessionMessagesResponse(session_id=session_id, messages=serialized)


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    state: AppState = Depends(get_app_state),
) -> dict[str, str]:
    """Delete a session."""
    mgr = SessionManager(state)
    deleted = mgr.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    return {"status": "deleted", "session_id": session_id}
