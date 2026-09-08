"""HITL state machine — persistent interrupt state for pause-resume.

Inspired by NooS DALFlowPersistence.pending_feedback table pattern.
In NooS, when a Flow needs human feedback, it saves state to MySQL
pending_feedback table, then resumes by loading that state back.

CC's version uses SQLAlchemy async (open-source, NOT携程DAL) with
the pending_feedback table defined in sql_schema.py. The state machine
transitions are:

  PENDING_INPUT → INPUT_RECEIVED → PROCESSING → COMPLETED/FAILED

Each transition is persisted to the database, enabling:
- Cross-process resume (service restart doesn't lose interrupt state)
- Audit trail (every interrupt + response is logged)
- Query patterns (find all sessions awaiting input)

Usage:
    machine = HitlStateMachine(session_factory)
    await machine.save_pending(session_id, prompt="Approve file write?", context=...)
    ...
    feedback = await machine.load_pending(session_id)
    await machine.resume(session_id, response="yes")
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from sqlalchemy import select, delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cc.session.sql_schema import PendingFeedbackRow, SessionRow

logger = logging.getLogger(__name__)


class HitlState(str, Enum):
    """HITL interrupt state machine transitions."""
    PENDING_INPUT = "pending_input"    # Waiting for human feedback
    INPUT_RECEIVED = "input_received"  # Feedback received, resuming
    PROCESSING = "processing"          # Agent is processing after resume
    COMPLETED = "completed"            # Turn finished normally
    FAILED = "failed"                  # Turn finished with error


from dataclasses import dataclass, field


@dataclass
class PendingFeedbackData:
    """Loaded pending feedback data."""
    session_id: str
    interrupt_id: str
    prompt: str
    choices: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


class HitlStateMachine:
    """HITL interrupt state machine backed by SQL pending_feedback table.

    Provides atomic save/load/resume operations for human-in-the-loop
    interrupt flow. One pending per session — saves use REPLACE semantics
    (upsert), so only the latest interrupt is stored.
    """

    def __init__(self, session_factory: async_sessionmaker) -> None:
        self._session_factory = session_factory

    async def save_pending(
        self,
        session_id: str,
        prompt: str,
        interrupt_id: str | None = None,
        choices: list[str] | None = None,
        context: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        """Save HITL interrupt state (REPLACE semantics).

        Only one pending per session. If a previous interrupt exists,
        it's overwritten (just like NooS REPLACE INTO).
        """
        if interrupt_id is None:
            interrupt_id = f"hitl-{session_id}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"

        async with self._session_factory() as session:
            # Upsert: delete existing + insert new
            await session.execute(
                delete(PendingFeedbackRow).where(
                    PendingFeedbackRow.session_id == session_id
                )
            )
            row = PendingFeedbackRow(
                session_id=session_id,
                interrupt_id=interrupt_id,
                context_json=json.dumps(context or {}, ensure_ascii=False),
                state_json=json.dumps(state or {}, ensure_ascii=False),
                prompt=prompt,
                choices=json.dumps(choices or [], ensure_ascii=False),
            )
            session.add(row)

            # Also update session state to paused
            await session.execute(
                update(SessionRow)
                .where(SessionRow.id == session_id)
                .values(state=HitlState.PENDING_INPUT.value)
            )

            await session.commit()
            logger.info("HITL pending saved: session=%s, interrupt=%s", session_id, interrupt_id)

    async def load_pending(self, session_id: str) -> PendingFeedbackData | None:
        """Load pending feedback for a session.

        Returns None if no pending feedback exists (session is not paused).
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(PendingFeedbackRow).where(
                    PendingFeedbackRow.session_id == session_id
                )
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None

            return PendingFeedbackData(
                session_id=row.session_id,
                interrupt_id=row.interrupt_id,
                prompt=row.prompt,
                choices=json.loads(row.choices) if row.choices else [],
                context=json.loads(row.context_json) if row.context_json else {},
                state=json.loads(row.state_json) if row.state_json else {},
            )

    async def resume(
        self,
        session_id: str,
        response: str,
    ) -> PendingFeedbackData | None:
        """Resume a paused session with human feedback.

        Returns the pending feedback data (for context recovery),
        then deletes the pending row (completing the HITL cycle).

        State transition: PENDING_INPUT → INPUT_RECEIVED → PROCESSING
        """
        pending = await self.load_pending(session_id)
        if pending is None:
            return None

        async with self._session_factory() as session:
            # Delete the pending row (feedback consumed)
            await session.execute(
                delete(PendingFeedbackRow).where(
                    PendingFeedbackRow.session_id == session_id
                )
            )

            # Update session state to processing
            await session.execute(
                update(SessionRow)
                .where(SessionRow.id == session_id)
                .values(state=HitlState.PROCESSING.value)
            )

            await session.commit()
            logger.info("HITL resumed: session=%s, response=%s", session_id, response[:50])

        return pending

    async def complete(self, session_id: str, status: HitlState = HitlState.COMPLETED) -> None:
        """Mark session as completed/failed after processing."""
        async with self._session_factory() as session:
            await session.execute(
                update(SessionRow)
                .where(SessionRow.id == session_id)
                .values(state=status.value)
            )
            await session.commit()

    async def list_pending(self) -> list[str]:
        """List all session IDs that have pending feedback."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(PendingFeedbackRow.session_id)
            )
            return [row for row in result.scalars().all()]