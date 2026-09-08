"""Audit trace query endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from cc.audit.storage import AuditTraceStorage

router = APIRouter()


def _get_storage() -> AuditTraceStorage:
    return AuditTraceStorage()


@router.get("/traces")
async def list_traces(
    date: str | None = Query(default=None),
    policy: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List audit traces with optional filters."""
    storage = _get_storage()
    traces = await storage.list_traces(date=date, policy=policy, limit=limit, offset=offset)
    stats = await storage.get_stats()
    return {
        "traces": [json.loads(t.to_json()) for t in traces],
        "stats": stats,
        "limit": limit,
        "offset": offset,
    }


@router.get("/traces/{execution_id}")
async def get_trace(execution_id: str) -> dict[str, Any]:
    """Get a single audit trace by execution_id."""
    storage = _get_storage()
    trace = await storage.get_trace(execution_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace not found: {execution_id}")
    return json.loads(trace.to_json())
