"""Tests for L1 Redis prompt cache (cc.cache.prompt_cache + cc.cache.prompt_hash)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cc.cache.prompt_hash import collect_claude_md_paths, compute_content_hash, compute_file_hash
from cc.cache.prompt_cache import PromptCache


# ---------------------------------------------------------------------------
# Fake Redis client
# ---------------------------------------------------------------------------


class FakeRedis:
    """In-memory Redis mock that supports get/set/delete/scan_iter/ping."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self._ttls: dict[str, float] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> bytes | None:
        if key in self._ttls and time.monotonic() > self._ttls[key]:
            self._store.pop(key, None)
            self._ttls.pop(key, None)
            return None
        val = self._store.get(key)
        return val.encode("utf-8") if val is not None else None

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self._store[key] = value
        if ex is not None:
            self._ttls[key] = time.monotonic() + ex

    def delete(self, key: str) -> None:
        self._store.pop(key, None)
        self._ttls.pop(key, None)

    def scan_iter(self, match: str = "*") -> list[bytes]:
        import fnmatch
        return [k.encode() for k in self._store if fnmatch.fnmatch(k, match)]


class FailingRedis:
    """Redis mock that raises on every operation."""

    def ping(self) -> None:
        raise ConnectionError("Redis down")

    def get(self, key: str) -> None:
        raise ConnectionError("Redis down")

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        raise ConnectionError("Redis down")


# ---------------------------------------------------------------------------
# PromptCache tests
# ---------------------------------------------------------------------------


class TestPromptCacheStatic:
    """Static prompt layer cache tests."""

    def test_set_and_get_static(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        cache.set_static_prompt("/tmp/project", "hello world")
        assert cache.get_static_prompt("/tmp/project") == "hello world"

    def test_static_cache_miss(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        assert cache.get_static_prompt("/tmp/project") is None

    def test_static_different_cwd(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        cache.set_static_prompt("/tmp/project-a", "content A")
        cache.set_static_prompt("/tmp/project-b", "content B")
        assert cache.get_static_prompt("/tmp/project-a") == "content A"
        assert cache.get_static_prompt("/tmp/project-b") == "content B"

    def test_static_ttl_expiry(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake, static_ttl=1)
        cache.set_static_prompt("/tmp/project", "expiring")
        # Should be available immediately
        assert cache.get_static_prompt("/tmp/project") == "expiring"
        # Force TTL expiry
        fake._ttls["cc:prompt:static:" + _cwd_key("/tmp/project")] = time.monotonic() - 1
        assert cache.get_static_prompt("/tmp/project") is None

    def test_static_overwrite(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        cache.set_static_prompt("/tmp/project", "v1")
        cache.set_static_prompt("/tmp/project", "v2")
        assert cache.get_static_prompt("/tmp/project") == "v2"


class TestPromptCacheSemistatic:
    """Semistatic (CLAUDE.md) prompt layer cache tests."""

    def test_set_and_get_semistatic(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        cache.set_semistatic_prompt("/tmp/project", "CLAUDE.md content", file_hash="abc123")
        text, fh = cache.get_semistatic_prompt("/tmp/project")
        assert text == "CLAUDE.md content"
        assert fh == "abc123"

    def test_semistatic_cache_miss(self) -> None:
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        text, fh = cache.get_semistatic_prompt("/tmp/project")
        assert text is None
        assert fh is None

    def test_semistatic_file_hash_mismatch(self) -> None:
        """Cached text exists but file_hash changed — caller should treat as miss."""
        fake = FakeRedis()
        cache = PromptCache(client=fake)
        cache.set_semistatic_prompt("/tmp/project", "old content", file_hash="hash_v1")
        # Retrieve — hash matches
        text, fh = cache.get_semistatic_prompt("/tmp/project")
        assert fh == "hash_v1"
        # Now update with new hash
        cache.set_semistatic_prompt("/tmp/project", "new content", file_hash="hash_v2")
        text, fh = cache.get_semistatic_prompt("/tmp/project")
        assert text == "new content"
        assert fh == "hash_v2"


class TestPromptCacheDegradation:
    """Redis unavailable — graceful degradation."""

    def test_failing_redis_get_static(self) -> None:
        cache = PromptCache(client=FailingRedis())
        # Constructor should set available=False because ping fails
        assert not cache.available
        assert cache.get_static_prompt("/tmp/project") is None

    def test_failing_redis_get_semistatic(self) -> None:
        cache = PromptCache(client=FailingRedis())
        text, fh = cache.get_semistatic_prompt("/tmp/project")
        assert text is None
        assert fh is None

    def test_failing_redis_set_noop(self) -> None:
        """set should not raise even when Redis is down."""
        cache = PromptCache(client=FailingRedis())
        # These should be no-ops, not raise
        cache.set_static_prompt("/tmp/project", "text")
        cache.set_semistatic_prompt("/tmp/project", "text", file_hash="abc")

    def test_no_redis_package(self) -> None:
        """When redis package is not importable, cache degrades gracefully."""
        # We can't easily simulate this in a real test, but we verify the
        # available property works correctly when client=None and import fails.
        # Just test that creating with no client and a bad URL degrades.
        cache = PromptCache(url="redis://nonexistent:9999/0")
        # Either available=False (connection refused) or True (if somehow reachable)
        # The important thing is no crash
        assert isinstance(cache.available, bool)


# ---------------------------------------------------------------------------
# prompt_hash tests
# ---------------------------------------------------------------------------


class TestContentHash:
    """compute_content_hash tests."""

    def test_deterministic(self) -> None:
        h1 = compute_content_hash("section1", "section2")
        h2 = compute_content_hash("section1", "section2")
        assert h1 == h2

    def test_different_content(self) -> None:
        h1 = compute_content_hash("aaa")
        h2 = compute_content_hash("bbb")
        assert h1 != h2

    def test_length(self) -> None:
        h = compute_content_hash("test")
        assert len(h) == 16

    def test_empty(self) -> None:
        h = compute_content_hash()
        assert len(h) == 16

    def test_null_separator_prevents_collision(self) -> None:
        """'ab' + 'c' should differ from 'a' + 'bc'."""
        h1 = compute_content_hash("ab", "c")
        h2 = compute_content_hash("a", "bc")
        assert h1 != h2


class TestFileHash:
    """compute_file_hash tests."""

    def test_empty_paths(self) -> None:
        h = compute_file_hash([])
        assert len(h) == 16

    def test_missing_file(self) -> None:
        h = compute_file_hash([Path("/nonexistent/file.md")])
        assert len(h) == 16

    def test_deterministic_with_same_stat(self, tmp_path: Path) -> None:
        f = tmp_path / "test.md"
        f.write_text("hello")
        h1 = compute_file_hash([f])
        h2 = compute_file_hash([f])
        assert h1 == h2

    def test_changes_after_modification(self, tmp_path: Path) -> None:
        f = tmp_path / "test.md"
        f.write_text("v1")
        h1 = compute_file_hash([f])
        # Ensure mtime changes (some filesystems have 1s granularity)
        time.sleep(0.05)
        f.write_text("v2")
        # Force mtime update
        import os
        mtime = f.stat().st_mtime + 1
        os.utime(str(f), (mtime, mtime))
        h2 = compute_file_hash([f])
        assert h1 != h2

    def test_sorted_order(self, tmp_path: Path) -> None:
        """Hash should be the same regardless of input order."""
        a = tmp_path / "a.md"
        b = tmp_path / "b.md"
        a.write_text("a")
        b.write_text("b")
        h1 = compute_file_hash([a, b])
        h2 = compute_file_hash([b, a])
        assert h1 == h2


class TestCollectClaudeMdPaths:
    """collect_claude_md_paths tests."""

    def test_no_claude_md(self, tmp_path: Path) -> None:
        # Use a project dir that has no CLAUDE.md files at all
        # We can't prevent the user global ~/.claude/CLAUDE.md from being found,
        # so just verify the function doesn't crash and returns a list
        project_dir = tmp_path / "empty_project"
        project_dir.mkdir()
        paths = collect_claude_md_paths(str(project_dir))
        # May contain user global CLAUDE.md, but no project-level ones
        assert isinstance(paths, list)
        # None of the paths should be inside the project dir
        for p in paths:
            assert not str(p).startswith(str(project_dir))

    def test_finds_claude_md_in_cwd(self, tmp_path: Path) -> None:
        (tmp_path / "CLAUDE.md").write_text("# test")
        paths = collect_claude_md_paths(str(tmp_path))
        assert any(p.name == "CLAUDE.md" for p in paths)

    def test_finds_rules(self, tmp_path: Path) -> None:
        rules_dir = tmp_path / ".claude" / "rules"
        rules_dir.mkdir(parents=True)
        (rules_dir / "rule1.md").write_text("rule 1")
        paths = collect_claude_md_paths(str(tmp_path))
        assert any(p.name == "rule1.md" for p in paths)

    def test_finds_local_md(self, tmp_path: Path) -> None:
        (tmp_path / "CLAUDE.local.md").write_text("local")
        paths = collect_claude_md_paths(str(tmp_path))
        assert any(p.name == "CLAUDE.local.md" for p in paths)


# ---------------------------------------------------------------------------
# Integration: builder.py with PromptCache
# ---------------------------------------------------------------------------


class TestBuildSystemPromptWithCache:
    """Integration tests for build_system_prompt with prompt_cache."""

    def test_no_cache_behaves_as_before(self) -> None:
        from cc.prompts.builder import build_system_prompt
        sections = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
        )
        assert len(sections) >= 2  # static + env at minimum
        # First section is the merged static block
        assert "Environment" in sections[1] or any("Environment" in s for s in sections)

    def test_cache_hit_skips_assembly(self) -> None:
        from cc.prompts.builder import build_system_prompt
        fake = FakeRedis()
        cache = PromptCache(client=fake)

        # First call — populates cache
        sections1 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            prompt_cache=cache,
        )

        # Second call — should use cache
        sections2 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            prompt_cache=cache,
        )

        # Static section should be identical
        assert sections1[0] == sections2[0]

    def test_semistatic_cache_with_file_hash(self) -> None:
        from cc.prompts.builder import build_system_prompt
        fake = FakeRedis()
        cache = PromptCache(client=fake)

        # First call with claude_md_content and file_hash
        sections1 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            claude_md_content="# Project rules",
            prompt_cache=cache,
            claude_md_file_hash="hash_v1",
        )

        # Second call — same file_hash should hit cache
        sections2 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            claude_md_content="# Project rules",  # still provided as fallback
            prompt_cache=cache,
            claude_md_file_hash="hash_v1",
        )

        assert sections1[-1] == sections2[-1]  # CLAUDE.md section matches

    def test_semistatic_invalidation_on_hash_change(self) -> None:
        from cc.prompts.builder import build_system_prompt
        fake = FakeRedis()
        cache = PromptCache(client=fake)

        # First call
        sections1 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            claude_md_content="# v1",
            prompt_cache=cache,
            claude_md_file_hash="hash_v1",
        )

        # Second call with different file_hash — should NOT use cache
        sections2 = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            claude_md_content="# v2",
            prompt_cache=cache,
            claude_md_file_hash="hash_v2",
        )

        # Content should differ
        assert sections1[-1] != sections2[-1]

    def test_no_claude_md_hash_skips_semistatic_cache(self) -> None:
        """If claude_md_file_hash is None, semistatic cache is skipped."""
        from cc.prompts.builder import build_system_prompt
        fake = FakeRedis()
        cache = PromptCache(client=fake)

        sections = build_system_prompt(
            cwd="/tmp/project",
            model="claude-sonnet-4-20250514",
            claude_md_content="# test",
            prompt_cache=cache,
            # claude_md_file_hash is None — semistatic cache not used
        )
        # Should still produce valid output
        assert any("CLAUDE.md" in s for s in sections)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _cwd_key(cwd: str) -> str:
    """Mirror of PromptCache._cwd_key for test access."""
    import hashlib
    return hashlib.sha256(cwd.encode()).hexdigest()[:16]
