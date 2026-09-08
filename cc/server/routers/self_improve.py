"""Read-only self-improvement report endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from cc.memory.scope import build_scope, match_prefix
from cc.config import get_config
from cc.self_improve.experience import (
    ExperienceStore,
    SkillProposalStore,
    approve_skill_proposal,
    create_skill_proposal_for_lesson,
    reject_skill_proposal,
)
from cc.self_improve.storage import SelfImproveReportStorage

router = APIRouter()


def _get_storage() -> SelfImproveReportStorage:
    return SelfImproveReportStorage()


@router.get("/reports")
async def list_reports(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List recent self-improvement dry-run reports."""
    reports = await _get_storage().list_reports(limit=limit, offset=offset)
    return {
        "reports": [report.to_dict() for report in reports],
        "limit": limit,
        "offset": offset,
    }


@router.get("/reports/{run_id}")
async def get_report(run_id: str) -> dict[str, Any]:
    """Get a single self-improvement report by run id."""
    report = await _get_storage().get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Self-improve report not found: {run_id}")
    return report.to_dict()


@router.get("/experiences")
async def list_experiences(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    cwd: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """List persisted reflection lessons for the current project scope."""
    cfg = get_config()
    scope = build_scope(user_id if user_id is not None else cfg.user_id, cwd or "")
    lessons = await ExperienceStore().list_lessons(scope=scope, limit=limit, offset=offset)
    return {
        "experiences": [lesson.to_dict() for lesson in lessons],
        "scope": scope,
        "limit": limit,
        "offset": offset,
    }


@router.get("/skill-proposals")
async def list_skill_proposals(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    cwd: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """List human-review skill promotion proposals."""
    cfg = get_config()
    scope = build_scope(user_id if user_id is not None else cfg.user_id, cwd or "")
    proposals = await SkillProposalStore().list_proposals(
        scope=scope,
        status=status,
        limit=limit,
        offset=offset,
    )
    return {
        "proposals": [proposal.to_dict() for proposal in proposals],
        "scope": scope,
        "limit": limit,
        "offset": offset,
    }


@router.post("/skill-proposals/from-lesson/{lesson_id}")
async def create_skill_proposal(
    lesson_id: str,
    cwd: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Create a read-only skill proposal from a persisted experience lesson."""
    cfg = get_config()
    scope = build_scope(user_id if user_id is not None else cfg.user_id, cwd or "")
    lesson = await ExperienceStore().get_lesson(lesson_id)
    if lesson is None or not match_prefix(lesson.scope, scope):
        raise HTTPException(status_code=404, detail=f"Experience lesson not found: {lesson_id}")
    proposal = await create_skill_proposal_for_lesson(lesson_id)
    if proposal is None:
        raise HTTPException(
            status_code=400,
            detail=f"Lesson {lesson_id} does not meet confidence threshold for skill promotion",
        )
    return proposal.to_dict()


@router.post("/skill-proposals/{proposal_id}/approve")
async def approve_proposal(proposal_id: str) -> dict[str, Any]:
    """Approve a safe pending skill proposal and write SKILL.md."""
    try:
        proposal, written_path = await approve_skill_proposal(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = proposal.to_dict()
    payload["written_path"] = written_path
    return payload


@router.post("/skill-proposals/{proposal_id}/reject")
async def reject_proposal(proposal_id: str) -> dict[str, Any]:
    """Reject a pending skill proposal without writing files."""
    try:
        proposal = await reject_skill_proposal(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return proposal.to_dict()
