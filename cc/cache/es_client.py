"""DEPRECATED: Elasticsearch client for conversation history indexing.

This module is deprecated (Batch 31). Full-text search is now handled by
pgvector + PostgreSQL tsvector/ILIKE. The vector-based approach unifies
all search under one engine, eliminating the need for a separate ES container.

Do not use this module in new code. It is preserved for backward compatibility
but will be removed after Batch 31 is verified in production.

See cc/memory/conversation_index.py for the replacement.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


class ESClient:
    """Elasticsearch client for conversation history.

    Usage::

        client = ESClient()                          # auto-connects to localhost:9200
        client = ESClient(url="http://es:9200", user="elastic", password="pw")

        # Index a conversation turn
        client.index_conversation(
            session_id="abc123", turn_index=5, role="user",
            content="How do I fix the auth bug?", tools_used=[], tags=["debug"],
        )

        # Search
        results = client.search_conversation("auth bug fix", limit=10)

    When ES is down or the ``elasticsearch`` package is not installed,
    every method returns empty results / logs warnings — callers must
    handle the "no data" case gracefully.
    """

    def __init__(
        self,
        url: str | None = None,
        user: str | None = None,
        password: str | None = None,
        index_prefix: str = "cc_",
        index_name: str = "conversation",
    ) -> None:
        self._index = f"{index_prefix}{index_name}"
        self._available: bool | None = None
        self._client: Any = None

        import os
        self._url = url or os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
        self._user = user or os.environ.get("ELASTICSEARCH_USER", "elastic")
        self._password = password or os.environ.get("ELASTICSEARCH_PASSWORD", "123456")

        self._connect()

    def _connect(self) -> None:
        """Lazy-connect to Elasticsearch."""
        try:
            from elasticsearch import Elasticsearch  # type: ignore[import-untyped]
        except ImportError:
            logger.debug("elasticsearch package not installed, conversation history search disabled")
            self._available = False
            return

        try:
            self._client = Elasticsearch(
                self._url,
                basic_auth=(self._user, self._password),
                request_timeout=10,
            )
            self._client.ping()
            self._ensure_index()
            self._available = True
        except Exception as exc:
            logger.debug("ES unavailable for conversation history: %s", exc)
            self._client = None
            self._available = False

    def _ensure_index(self) -> None:
        """Create the conversation index with proper mapping if it doesn't exist."""
        if self._client is None:
            return

        if self._client.indices.exists(index=self._index):
            return

        mapping = {
            "properties": {
                "session_id": {"type": "keyword"},
                "turn_index": {"type": "integer"},
                "role": {"type": "keyword"},
                "content": {"type": "text"},
                "timestamp": {"type": "date"},
                "tools_used": {"type": "keyword"},
                "tags": {"type": "keyword"},
                "project_hash": {"type": "keyword"},
            }
        }
        try:
            self._client.indices.create(index=self._index, mappings=mapping)
        except Exception as exc:
            logger.debug("Failed to create ES index %s: %s", self._index, exc)

    # --- public API -----------------------------------------------------------

    def index_conversation(
        self,
        session_id: str,
        turn_index: int,
        role: str,
        content: str,
        tools_used: list[str] | None = None,
        tags: list[str] | None = None,
        project_hash: str | None = None,
    ) -> None:
        """Index a conversation turn or compact summary.

        Silently logs and returns on failure.
        """
        if not self._available or self._client is None:
            return

        doc = {
            "session_id": session_id,
            "turn_index": turn_index,
            "role": role,
            "content": content,
            "timestamp": datetime.now(UTC).isoformat(),
            "tools_used": tools_used or [],
            "tags": tags or [],
            "project_hash": project_hash or "",
        }

        doc_id = hashlib.sha256(
            f"{session_id}:{turn_index}:{role}".encode()
        ).hexdigest()[:16]

        try:
            self._client.index(index=self._index, id=doc_id, document=doc)
        except Exception as exc:
            logger.debug("ES index conversation failed: %s", exc)

    def search_conversation(
        self,
        query: str,
        session_id: str | None = None,
        project_hash: str | None = None,
        role: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search conversation history by keyword.

        Returns list of matching documents sorted by relevance (ES _score).
        Each document is a dict with keys: session_id, turn_index, role,
        content, timestamp, tools_used, tags, project_hash, score.
        """
        if not self._available or self._client is None:
            return []

        must = [{"match": {"content": {"query": query, "operator": "and"}}}]
        filters: list[dict] = []

        if session_id:
            filters.append({"term": {"session_id": session_id}})
        if project_hash:
            filters.append({"term": {"project_hash": project_hash}})
        if role:
            filters.append({"term": {"role": role}})

        body: dict[str, Any] = {
            "size": limit,
            "query": {"bool": {"must": must}},
            "sort": [{"_score": {"order": "desc"}}, {"turn_index": {"order": "asc"}}],
        }

        if filters:
            body["query"]["bool"]["filter"] = filters

        try:
            response = self._client.search(index=self._index, body=body)
        except Exception as exc:
            logger.debug("ES search conversation failed: %s", exc)
            return []

        results = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit["_source"]
            source["score"] = hit.get("_score", 0.0)
            results.append(source)

        return results

    def delete_session(self, session_id: str) -> None:
        """Delete all documents for a given session_id."""
        if not self._available or self._client is None:
            return

        try:
            self._client.delete_by_query(
                index=self._index,
                body={"query": {"term": {"session_id": session_id}}},
            )
        except Exception as exc:
            logger.debug("ES delete session failed: %s", exc)

    @property
    def available(self) -> bool:
        """Whether ES is reachable and the client is operational."""
        return self._available is True
