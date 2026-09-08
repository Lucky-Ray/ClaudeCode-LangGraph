"""Redis-backed session storage for multi-instance deployments.

Implements the :class:`~cc.session.base.SessionBackend` Protocol so it is a
drop-in alternative to :class:`~cc.session.jsonl_backend.JsonlBackend`. Each
session is stored as a single JSON blob under ``{prefix}{session_id}``,
reusing the same message (de)serialization helpers as the JSONL backend so the
on-the-wire format stays consistent.

The Redis client is injectable — pass any object implementing ``get``/``set``/
``delete``/``scan_iter`` (e.g. ``redis.Redis``). When no client is given the
``redis`` package is imported lazily and a client is created from ``url``;
if ``redis`` is not installed an informative ImportError is raised only at
construction time, so importing this module never requires the dependency.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from cc.session.base import SessionData, SessionMeta
from cc.session.jsonl_backend import _message_to_record, _record_to_message

logger = logging.getLogger(__name__)


def _decode(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


class RedisBackend:
    """Redis session backend. Implements SessionBackend Protocol."""

    def __init__(
        self,
        client: Any | None = None,
        url: str = "redis://localhost:6379/0",
        key_prefix: str = "cc:session:",
        ttl_seconds: int | None = None,
    ) -> None:
        if client is None:
            try:
                import redis  # type: ignore[import-untyped]
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ImportError(
                    "RedisBackend requires the 'redis' package. "
                    "Install it with: pip install redis"
                ) from e
            client = redis.Redis.from_url(url)
        self._client = client
        self._prefix = key_prefix
        self._ttl = ttl_seconds

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}{session_id}"

    def _serialize(self, data: SessionData) -> str:
        now = datetime.now(UTC).isoformat()
        return json.dumps(
            {
                "session_id": data.session_id,
                "messages": [_message_to_record(m) for m in data.messages],
                "metadata": data.metadata,
                "created_at": data.created_at or now,
                "updated_at": now,
            },
            ensure_ascii=False,
        )

    def _deserialize(self, session_id: str, blob: str) -> SessionData | None:
        try:
            record = json.loads(blob)
        except json.JSONDecodeError as e:
            logger.warning("Corrupt session blob for %s: %s", session_id, e)
            return None
        messages = []
        for rec in record.get("messages", []):
            msg = _record_to_message(rec)
            if msg is not None:
                messages.append(msg)
        return SessionData(
            session_id=record.get("session_id", session_id),
            messages=messages,
            metadata=record.get("metadata", {}),
            created_at=record.get("created_at", ""),
            updated_at=record.get("updated_at", ""),
        )

    async def load(self, session_id: str) -> SessionData | None:
        blob = _decode(self._client.get(self._key(session_id)))
        if blob is None:
            return None
        return self._deserialize(session_id, blob)

    async def save(self, session_id: str, data: SessionData) -> None:
        blob = self._serialize(data)
        if self._ttl:
            self._client.set(self._key(session_id), blob, ex=self._ttl)
        else:
            self._client.set(self._key(session_id), blob)

    async def delete(self, session_id: str) -> None:
        self._client.delete(self._key(session_id))

    async def list_sessions(self, limit: int = 20) -> list[SessionMeta]:
        metas: list[tuple[str, SessionMeta]] = []
        for raw_key in self._client.scan_iter(match=f"{self._prefix}*"):
            key = _decode(raw_key)
            if key is None:
                continue
            session_id = key[len(self._prefix):]
            blob = _decode(self._client.get(key))
            if blob is None:
                continue
            try:
                record = json.loads(blob)
            except json.JSONDecodeError:
                continue
            updated = record.get("updated_at", "")
            metas.append(
                (
                    updated,
                    SessionMeta(
                        session_id=session_id,
                        created_at=record.get("created_at", ""),
                        updated_at=updated,
                    ),
                )
            )
        metas.sort(key=lambda x: x[0], reverse=True)
        return [meta for _, meta in metas[:limit]]
