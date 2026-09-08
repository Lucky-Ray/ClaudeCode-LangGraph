"""Memory metadata schema — SQLAlchemy ORM model for dedup, conflict, and audit.

Stores metadata about every memory entry (name, type, scope, content_hash,
timestamps) alongside the vector store. This enables:
- Exact dedup (content_hash comparison)
- Conflict detection (same name+type+scope → overwrite)
- Orphan cleanup (file_path tracking)
- Time decay (last_used_at for scoring)

Uses async SQLAlchemy (aiosqlite for dev, asyncpg for production).
Table auto-creates on startup via Base.metadata.create_all().
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class MemoryMetadata(Base):
    """Metadata for each memory entry in the vector store.

    id = SHA256(scope + name + type)[:16] — unique per (scope, name, type).
    content_hash = SHA256(content)[:16] — used for exact dedup.
    """

    __tablename__ = "memory_metadata"

    id = Column(String(64), primary_key=True)
    name = Column(String(256), nullable=False)
    type = Column(String(32), nullable=False)  # user/feedback/project/reference
    scope = Column(String(512), nullable=False)  # /{user_id}/{project_hash}
    content_hash = Column(String(64), nullable=False)
    source = Column(String(64), default="extractor")  # extractor / manual / migrate
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    last_used_at = Column(DateTime, default=lambda: datetime.now(UTC))
    soft_deleted = Column(Boolean, default=False)
    file_path = Column(Text)  # Absolute path to .md file
    extra = Column(Text)  # JSON string for extensible metadata