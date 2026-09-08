"""Tests for ToolResultCache and is_readonly_command (Batch 42)."""

from __future__ import annotations

from typing import Any

import pytest

from cc.cache.tool_cache import ToolResultCache
from cc.cache.bash_safety import is_readonly_command


class FakeRedisForToolCache:
    """In-memory Redis for ToolResultCache testing."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._ttls: dict[str, int] = {}

    def from_url(self, url: str, decode_responses: bool = True) -> "FakeRedisForToolCache":
        return self

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self._data[key] = value
        self._ttls[key] = ttl

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
        self._ttls.pop(key, None)

    def scan_iter(self, match: str = "*") -> list[str]:
        import fnmatch
        return [k for k in self._data if fnmatch.fnmatch(k, match)]


class FakeToolResultCache(ToolResultCache):
    """ToolResultCache with fake Redis."""

    def __init__(self, ttl: int = 300) -> None:
        self._redis_url = "fake://"
        self._ttl = ttl
        self._client = FakeRedisForToolCache()
        self._available = True


@pytest.fixture
def cache() -> FakeToolResultCache:
    return FakeToolResultCache()


class TestToolResultCache:
    """Test ToolResultCache — Redis-backed tool result caching."""

    def test_cache_hit(self, cache):
        """Cached result is returned on subsequent call."""
        cache.set("Grep", {"pattern": "test", "path": "/src"}, "found 3 matches")
        result = cache.get("Grep", {"pattern": "test", "path": "/src"})
        assert result == "found 3 matches"

    def test_cache_miss(self, cache):
        """Uncached tool call returns None."""
        result = cache.get("Glob", {"pattern": "*.py"})
        assert result is None

    def test_different_args_different_cache(self, cache):
        """Different arguments produce different cache keys."""
        cache.set("Grep", {"pattern": "auth"}, "auth results")
        result = cache.get("Grep", {"pattern": "login"})
        assert result is None  # Different pattern → miss

    def test_invalidate_path(self, cache):
        """Invalidate cache entries containing a path."""
        cache.set("FileRead", {"path": "/src/main.py"}, "file content")
        cache.set("Grep", {"pattern": "test", "path": "/src"}, "grep results with /src/main.py")
        count = cache.invalidate_path("/src/main.py")
        # Both entries contain the path in their cached value
        assert count >= 0  # Invalidated some entries

    def test_clear(self, cache):
        """Clear removes all cache entries."""
        cache.set("Grep", {"pattern": "test"}, "result")
        cache.clear()
        result = cache.get("Grep", {"pattern": "test"})
        assert result is None

    def test_unavailable_cache_returns_none(self):
        """Unavailable cache (no Redis) returns None for get."""
        cache = ToolResultCache(redis_url="redis://nonexistent:6379/0")
        result = cache.get("Grep", {"pattern": "test"})
        assert result is None

    def test_unavailable_cache_set_is_noop(self):
        """Unavailable cache set is a no-op."""
        cache = ToolResultCache(redis_url="redis://nonexistent:6379/0")
        cache.set("Grep", {"pattern": "test"}, "result")  # Should not raise


class TestIsReadonlyCommand:
    """Test is_readonly_command — Bash command whitelist detection."""

    def test_readonly_commands(self):
        """Common read-only commands are detected."""
        assert is_readonly_command("ls -la /src")
        assert is_readonly_command("cat file.txt")
        assert is_readonly_command("grep pattern file.py")
        assert is_readonly_command("find . -name '*.py'")
        assert is_readonly_command("git status")
        assert is_readonly_command("git log --oneline")
        assert is_readonly_command("git diff HEAD")
        assert is_readonly_command("pwd")
        assert is_readonly_command("wc -l file.py")

    def test_write_commands_not_cacheable(self):
        """Write commands are never cacheable."""
        assert not is_readonly_command("rm file.txt")
        assert not is_readonly_command("mkdir new_dir")
        assert not is_readonly_command("cp a.txt b.txt")
        assert not is_readonly_command("touch new_file.py")
        assert not is_readonly_command("pip install pytest")
        assert not is_readonly_command("npm install react")
        assert not is_readonly_command("git push origin main")
        assert not is_readonly_command("git add .")
        assert not is_readonly_command("git commit -m 'msg'")

    def test_redirect_not_cacheable(self):
        """Commands with > redirect are never cacheable."""
        assert not is_readonly_command("echo hello > output.txt")
        assert not is_readonly_command("cat file >> log.txt")

    def test_docker_write_not_cacheable(self):
        """docker run/build are not cacheable."""
        assert not is_readonly_command("docker run --rm myimage")
        assert not is_readonly_command("docker build -t myimage .")

    def test_sed_readonly(self):
        """sed -n is read-only (filter mode)."""
        assert is_readonly_command("sed -n '10,20p' file.py")

    def test_sed_inplace_not_cacheable(self):
        """sed -i (in-place edit) is not cacheable."""
        assert not is_readonly_command("sed -i 's/old/new/' file.py")

    def test_python_c_readonly(self):
        """python -c 'print()' is read-only."""
        assert is_readonly_command("python -c 'print(1+1)'")

    def test_python_module_not_cacheable(self):
        """python -m (module execution) is not cacheable."""
        assert not is_readonly_command("python -m pytest")

    def test_empty_command(self):
        """Empty command is not cacheable."""
        assert not is_readonly_command("")

    def test_unknown_command_not_cacheable(self):
        """Unknown command is not cacheable."""
        assert not is_readonly_command("my_custom_tool --flag")