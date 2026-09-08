"""SQLAlchemy async ORM models for SQL session backend.

Inspired by NooS DALFlowPersistence (MySQL flow_states + pending_feedback),
but uses SQLAlchemy async (open-source, NOT携程DAL/Titan) with
aiosqlite for development and asyncpg for production.

Three tables:
1. sessions: session metadata (id, state, updated_at)
2. messages: individual messages within a session (role, content, timestamp)
3. pending_feedback: HITL interrupt state for pause-resume (session_id, context, state)

Why three tables instead of one big JSON blob (like NooS RedisSessionService):
  - Queryable: can search messages by role, content, time range
  - Auditable: each message is a separate row with its own timestamp
  - HITL recovery: pending_feedback is its own table with REPLACE semantics
    (one pending per session, atomic update)
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, Index
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class SessionRow(Base):
    """Session metadata row — one per session."""
    __tablename__ = "sessions"

    id = Column(String, primary_key=True)
    state = Column(String, default="active")  # active / paused / ended
    message_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    # Index for listing sessions sorted by update time
    __table_args__ = (
        Index("ix_sessions_updated_at", "updated_at"),
    )


class MessageRow(Base):
    """Individual message within a session."""
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False, index=True)
    role = Column(String, nullable=False)  # user / assistant / system / tool / compact_boundary
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_messages_session_timestamp", "session_id", "timestamp"),
    )


class PendingFeedbackRow(Base):
    """HITL interrupt state — one row per paused session.

    Inspired by NooS pending_feedback table with REPLACE INTO semantics.
    A session can only have ONE pending feedback at a time (the latest).
    When feedback is received, the row is deleted and the session resumes.
    """
    __tablename__ = "pending_feedback"

    session_id = Column(String, primary_key=True)
    interrupt_id = Column(String, nullable=False)
    context_json = Column(Text, nullable=False)  # what was asked (prompt, choices)
    state_json = Column(Text, nullable=False)  # session state at pause point
    prompt = Column(Text, nullable=False)  # the question asked to user
    choices = Column(Text, default="")  # JSON list of choices (optional)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))