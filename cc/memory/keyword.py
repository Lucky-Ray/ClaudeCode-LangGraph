"""Keyword search — exact/literal matching for filenames, function names, and identifiers.

Vector search handles semantic similarity, but fails on exact literal matches
(e.g. searching for "resilience.py" or "ResilientClient"). This module provides
keyword-based search that extracts entities from the query and matches them
against metadata fields (name, source, file_path) and content substrings.

For PostgreSQL backends: uses ILIKE on metadata JSONB fields.
For ChromaDB fallback: uses where_document filter on content.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)

# Patterns for extracting likely entity tokens from a query
_ENTITY_PATTERNS = [
    re.compile(r'\b\w+\.\w{1,6}\b'),      # filenames: resilience.py, main.rs
    re.compile(r'\b[A-Z]\w+\b'),            # CamelCase: ResilientClient, MemoryRetriever
    re.compile(r'\b\w+_\w+\b'),             # snake_case: build_scope, is_duplicate
]


def extract_entities(query: str) -> list[str]:
    """Extract likely entity tokens (filenames, identifiers) from a query.

    Returns deduplicated list of tokens that look like code entities.
    """
    entities: set[str] = set()
    for pattern in _ENTITY_PATTERNS:
        for match in pattern.finditer(query):
            entities.add(match.group())
    # Also split on spaces and include tokens ≥ 3 chars (partial keyword match)
    for token in query.split():
        token = token.strip()
        if len(token) >= 3:
            entities.add(token.lower())
    return list(entities)


def keyword_search(
    query: str,
    scope: str | None = None,
    k: int = 5,
    backend: VectorStorageBackend | None = None,
) -> list[dict[str, Any]]:
    """Search vector backend metadata using keyword/ILIKE matching.

    Uses backend.search() with query_text parameter when available (ChromaDB),
    or falls back to extracting entities and doing content ILIKE for PgVectorBackend.

    Returns list of dicts with keys: id, content, distance, metadata, score.
    distance here represents a fixed "keyword match distance" (0.3 = high match).
    """
    if backend is None:
        return []

    entities = extract_entities(query)
    if not entities:
        return []

    # Try ChromaDB-style text search first (if backend supports query_text)
    if hasattr(backend, 'search') and 'query_text' in _search_params(backend):
        try:
            results = backend.search(
                query_embedding=None,
                k=k * 2,  # Over-retrieve for filtering
                scope=scope,
                query_text=query,
            )
            return _rank_keyword_results(results, entities, k)
        except Exception as exc:
            logger.debug("Keyword text search failed: %s", exc)

    # For PgVectorBackend: search using ILIKE on content via SQL
    if hasattr(backend, '_session_factory'):
        return _pg_keyword_search(backend, entities, scope, k)

    # Generic fallback: filter vector search results by keyword presence
    try:
        # Use a zero-like embedding to get random results, then keyword-filter
        dummy_embedding = [0.0] * 384
        results = backend.search(query_embedding=dummy_embedding, k=k * 10, scope=scope)
        return _rank_keyword_results(results, entities, k)
    except Exception as exc:
        logger.warning("Keyword search fallback failed: %s", exc)
        return []


def _search_params(backend: Any) -> list[str]:
    """Inspect backend.search() parameter names."""
    import inspect
    try:
        sig = inspect.signature(backend.search)
        return list(sig.parameters.keys())
    except (ValueError, TypeError):
        return []


def _pg_keyword_search(
    backend: Any,
    entities: list[str],
    scope: str | None,
    k: int,
) -> list[dict[str, Any]]:
    """PgVectorBackend-specific keyword search using SQL ILIKE."""
    from sqlalchemy import text

    conditions = []
    params: dict[str, Any] = {}
    for i, entity in enumerate(entities[:10]):  # Limit to 10 entities
        conditions.append(f"(content ILIKE :kw{i} OR metadata::text ILIKE :kw{i})")
        params[f"kw{i}"] = f"%{entity}%"

    where_clause = " OR ".join(conditions)

    if scope:
        scope_clause = f"AND (scope = :scope OR scope LIKE :scope_prefix)"
        params["scope"] = scope
        params["scope_prefix"] = scope + "/%"
    else:
        scope_clause = ""

    sql = text(f"""
        SELECT id, content, scope, metadata
        FROM vector_memory
        WHERE ({where_clause}) {scope_clause}
        LIMIT :k
    """)
    params["k"] = k

    try:
        import asyncio
        import json

        async def _run() -> list[dict[str, Any]]:
            backend._ensure_initialized()
            await backend._ensure_table()
            async with backend._session_factory() as session:
                result = await session.execute(sql, params)
                rows = result.fetchall()
            docs = []
            for row in rows:
                docs.append({
                    "id": row[0],
                    "content": row[1],
                    "scope": row[2],
                    "distance": 0.3,  # Keyword match — fixed moderate distance
                    "metadata": json.loads(row[3]) if row[3] else {},
                })
            return docs

        return asyncio.run(_run())
    except Exception as exc:
        logger.warning("PgVector keyword search failed: %s", exc)
        return []


def _rank_keyword_results(
    results: list[dict[str, Any]],
    entities: list[str],
    k: int,
) -> list[dict[str, Any]]:
    """Rank keyword results by number of entity matches in content/metadata."""
    scored = []
    for r in results:
        content = r.get("content", "")
        metadata = r.get("metadata", {})
        meta_text = " ".join(str(v) for v in metadata.values())

        # Count how many entities appear in content or metadata
        match_count = sum(
            1 for e in entities
            if e.lower() in content.lower() or e.lower() in meta_text.lower()
        )

        if match_count == 0:
            continue

        # Keyword match score: more matches = lower distance (higher similarity)
        # Scale: match_count / len(entities) → distance 0.1..0.5
        ratio = match_count / max(len(entities), 1)
        r["distance"] = 0.5 * (1.0 - ratio)  # More matches → lower distance
        scored.append(r)

    # Sort by distance (ascending = more similar first)
    scored.sort(key=lambda x: x["distance"])
    return scored[:k]