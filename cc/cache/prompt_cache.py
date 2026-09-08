"""Redis-backed prompt cache for system prompt static/semistatic layers.

Caches the assembled text of prompt sections that rarely change between
conversation turns, so we skip redundant file reads and string concatenation.
Because the cached text is reused verbatim, the Anthropic API prompt cache
hit rate also improves (identical prefix → cache_control hit → 10% billing).

Two cache layers:
  - **static**: Section 1-8 (intro through SUMMARIZE_TOOL_RESULTS). TTL 30 min.
  - **semistatic**: CLAUDE.md + @includes + .claude/rules/*.md. TTL 10 min.

Both degrade silently when Redis is unavailable (returns None → caller falls
back to the original assembly path).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _cwd_key(cwd: str) -> str:
    """Deterministic short key from cwd path."""
    return hashlib.sha256(cwd.encode()).hexdigest()[:16]


class PromptCache:
    """Redis-backed cache for assembled prompt sections.

    Usage::

        cache = PromptCache()          # auto-connects to redis://localhost:6379/0
        cache = PromptCache(url="redis://:pw@host:6379/1")

        # Store
        cache.set_static_prompt(cwd, text, ttl=1800)
        cache.set_semistatic_prompt(cwd, text, file_hash="abc123", ttl=600)

        # Retrieve
        text = cache.get_static_prompt(cwd)
        text, fh = cache.get_semistatic_prompt(cwd)

    When Redis is down or the ``redis`` package is not installed, every method
    returns None / (None, None) — callers must fall back to on-the-fly assembly.
    """

    def __init__(
        self,
        client: Any | None = None,
        url: str = "redis://localhost:6379/0",
        static_ttl: int = 1800,
        semistatic_ttl: int = 600,
    ) -> None:
        self._static_ttl = static_ttl
        self._semistatic_ttl = semistatic_ttl
        self._available: bool | None = None  # None = not yet tested

        if client is not None:
            self._client = client
            # Verify injected client is reachable
            try:
                self._client.ping()
                self._available = True
            except Exception as exc:
                logger.debug("Injected Redis client unreachable: %s", exc)
                self._available = False
            return

        # Lazy Redis connection
        try:
            import redis  # type: ignore[import-untyped]
        except ImportError:
            logger.debug("redis package not installed, prompt cache disabled")
            self._client = None
            self._available = False
            return

        try:
            self._client = redis.Redis.from_url(url)
            # Verify connectivity
            self._client.ping()
            self._available = True
        except Exception as exc:
            logger.debug("Redis unavailable for prompt cache: %s", exc)
            self._client = None
            self._available = False

    # --- public API -----------------------------------------------------------

    def get_static_prompt(self, cwd: str) -> str | None:
        """Return cached static prompt text, or None on miss / Redis down."""
        if not self._available:
            return None
        try:
            raw = self._client.get(f"cc:prompt:static:{_cwd_key(cwd)}")
            return raw.decode("utf-8") if raw else None
        except Exception as exc:
            logger.debug("prompt cache GET static failed: %s", exc)
            return None

    def set_static_prompt(self, cwd: str, text: str, ttl: int | None = None) -> None:
        """Store assembled static prompt text."""
        if not self._available:
            return
        try:
            self._client.set(
                f"cc:prompt:static:{_cwd_key(cwd)}",
                text,
                ex=ttl or self._static_ttl,
            )
        except Exception as exc:
            logger.debug("prompt cache SET static failed: %s", exc)

    def get_semistatic_prompt(self, cwd: str) -> tuple[str | None, str | None]:
        """Return (cached text, file_hash) or (None, None) on miss / Redis down."""
        if not self._available:
            return None, None
        try:
            key = f"cc:prompt:semistatic:{_cwd_key(cwd)}"
            raw = self._client.get(key)
            if raw is None:
                return None, None
            data = json.loads(raw.decode("utf-8"))
            return data.get("text"), data.get("file_hash")
        except Exception as exc:
            logger.debug("prompt cache GET semistatic failed: %s", exc)
            return None, None

    def set_semistatic_prompt(
        self, cwd: str, text: str, file_hash: str, ttl: int | None = None,
    ) -> None:
        """Store assembled semistatic prompt text alongside its file hash."""
        if not self._available:
            return
        try:
            key = f"cc:prompt:semistatic:{_cwd_key(cwd)}"
            blob = json.dumps({"text": text, "file_hash": file_hash}, ensure_ascii=False)
            self._client.set(key, blob, ex=ttl or self._semistatic_ttl)
        except Exception as exc:
            logger.debug("prompt cache SET semistatic failed: %s", exc)

    @property
    def available(self) -> bool:
        """Whether Redis is reachable and the cache is operational."""
        return self._available is True
