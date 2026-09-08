"""SQL session backend — SQLAlchemy async with PostgreSQL (production) or SQLite (dev).

Production: PostgreSQL 16 + pgvector (docker-compose cc_postgres)
  URL: postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory

Dev/testing: SQLite (aiosqlite, no external service needed)
  URL: sqlite+aiosqlite:///cc_sessions.db

PostgreSQL handles both structured data (session/messages/pending_feedback)
and vector memory (pgvector extension for kNN search).

The SqlBackend implements SessionBackend Protocol and can be wrapped
with CompactingBackend just like JsonlBackend/RedisBackend.

HITL state machine: pending_feedback table provides persistent
interrupt state, enabling session pause → feedback → resume
across process restarts (NooS pattern).
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, delete, update, func
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    create_async_engine,
    async_sessionmaker,
)

from cc.session.base import SessionData, SessionMeta, SessionBackend
from cc.session.sql_schema import Base, SessionRow, MessageRow, PendingFeedbackRow
from cc.models.messages import UserMessage, AssistantMessage, CompactBoundaryMessage

logger = logging.getLogger(__name__)

# Message role mapping: CC internal class → SQL row role string
_ROLE_MAP: dict[str, str] = {
    "UserMessage": "user",
    "AssistantMessage": "assistant",
    "CompactBoundaryMessage": "compact_boundary",
}


def _message_to_row(session_id: str, msg: Any) -> dict[str, Any]:
    """Convert CC Message to MessageRow dict."""
    role = _ROLE_MAP.get(type(msg).__name__, getattr(msg, "role", "unknown"))
    content = getattr(msg, "content", None) or getattr(msg, "summary", "")
    if isinstance(content, list):
        # Content blocks → JSON string
        content = json.dumps(content, ensure_ascii=False, default=str)
    return {
        "session_id": session_id,
        "role": role,
        "content": str(content),
    }


def _row_to_message(row: MessageRow) -> Any:
    """Convert MessageRow back to CC Message."""
    role = row.role
    content = row.content

    # Try to parse JSON content blocks
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            content = parsed
    except (json.JSONDecodeError, TypeError):
        pass

    if role == "user":
        return UserMessage(content=content)
    elif role == "assistant":
        return AssistantMessage(content=content)
    elif role == "compact_boundary":
        return CompactBoundaryMessage(summary=content)
    else:
        # Unknown role — store as generic UserMessage
        return UserMessage(content=content)


class SqlBackend(SessionBackend):
    """SQLAlchemy async session backend.

    Supports MySQL (production) and SQLite (dev/testing).
    MySQL URL: mysql+aiomysql://root:123456@localhost:3306/cc_sessions
    SQLite URL: sqlite+aiosqlite:///cc_sessions.db

    Creates tables automatically on first use. Implements SessionBackend
    Protocol and can be wrapped with CompactingBackend.
    """

    def __init__(self, url: str = "postgresql+asyncpg://postgres:123456@localhost:5432/cc_memory") -> None:
        self._engine: AsyncEngine = create_async_engine(url, echo=False)
        self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)
        self._initialized = False

    async def _ensure_tables(self) -> None:
        """Create tables if they don't exist."""
        if self._initialized:
            return
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self._initialized = True

    async def load(self, session_id: str) -> SessionData | None:
        """Load a session by ID."""
        await self._ensure_tables()
        async with self._session_factory() as session:
            # Load session metadata
            result = await session.execute(
                select(SessionRow).where(SessionRow.id == session_id)
            )
            session_row = result.scalar_one_or_none()
            if session_row is None:
                return None

            # Load messages
            msg_result = await session.execute(
                select(MessageRow)
                .where(MessageRow.session_id == session_id)
                .order_by(MessageRow.timestamp)
            )
            messages = [_row_to_message(row) for row in msg_result.scalars().all()]

            return SessionData(
                session_id=session_id,
                messages=messages,
                metadata={"state": session_row.state},
                created_at=session_row.created_at.isoformat() if session_row.created_at else "",
                updated_at=session_row.updated_at.isoformat() if session_row.updated_at else "",
            )

    async def save(self, session_id: str, data: SessionData) -> None:
        """Persist session data. Creates or updates."""
        await self._ensure_tables()
        async with self._session_factory() as session:
            # Upsert session row
            existing = await session.execute(
                select(SessionRow).where(SessionRow.id == session_id)
            )
            session_row = existing.scalar_one_or_none()

            if session_row is None:
                session_row = SessionRow(
                    id=session_id,
                    state=data.metadata.get("state", "active"),
                    message_count=data.message_count,
                )
                session.add(session_row)
            else:
                session_row.state = data.metadata.get("state", "active")
                session_row.message_count = data.message_count
                session_row.updated_at = datetime.now(UTC)

            # Delete old messages and re-insert (simplest approach)
            await session.execute(
                delete(MessageRow).where(MessageRow.session_id == session_id)
            )

            for msg in data.messages:
                row_dict = _message_to_row(session_id, msg)
                msg_row = MessageRow(**row_dict)
                session.add(msg_row)

            await session.commit()

    async def delete(self, session_id: str) -> None:
        """Delete a session and its messages."""
        await self._ensure_tables()
        async with self._session_factory() as session:
            await session.execute(
                delete(MessageRow).where(MessageRow.session_id == session_id)
            )
            await session.execute(
                delete(SessionRow).where(SessionRow.id == session_id)
            )
            # Also clean up any pending feedback
            await session.execute(
                delete(PendingFeedbackRow).where(PendingFeedbackRow.session_id == session_id)
            )
            await session.commit()

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        """List sessions ordered by recency."""
        await self._ensure_tables()
        async with self._session_factory() as session:
            result = await session.execute(
                select(SessionRow)
                .order_by(SessionRow.updated_at.desc())
                .limit(limit)
            )
            rows = result.scalars().all()
            return [
                SessionMeta(
                    session_id=row.id,
                    created_at=row.created_at.isoformat() if row.created_at else "",
                    updated_at=row.updated_at.isoformat() if row.updated_at else "",
                    message_count=row.message_count or 0,
                )
                for row in rows
            ]

    async def close(self) -> None:
        """Dispose the engine (cleanup)."""
        await self._engine.dispose()