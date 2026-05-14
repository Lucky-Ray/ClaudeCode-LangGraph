"""Command history endpoint.

Endpoints:
    GET /   List command history entries
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from cc.server.dependencies import AppState, get_app_state
from cc.server.models import HistoryEntryResponse, HistoryListResponse

router = APIRouter()


@router.get("", response_model=HistoryListResponse)
async def list_history(state: AppState = Depends(get_app_state)) -> HistoryListResponse:
    """List command history entries."""
    try:
        from cc.session.history import get_history

        entries_raw = get_history()
        entries = [
            HistoryEntryResponse(
                display=e.display,
                timestamp=e.timestamp,
                project=e.project,
                session_id=e.session_id,
            )
            for e in entries_raw
        ]
    except Exception:
        entries = []
    return HistoryListResponse(entries=entries)
