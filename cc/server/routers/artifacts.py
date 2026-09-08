"""Artifact read endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from cc.config import get_config
from cc.tools.artifacts import read_text_artifact

router = APIRouter()


@router.get("/{artifact_id}")
async def get_artifact(
    artifact_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20_000, ge=1, le=100_000),
) -> dict[str, object]:
    """Read a bounded slice from a stored artifact."""
    try:
        result = read_text_artifact(
            artifact_id,
            offset=offset,
            limit=limit,
            store_dir=get_config().tool_artifact_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact_id}") from exc
    return result.to_dict()
