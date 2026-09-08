"""Tests for UserProfile, extract_preferences, UserProfileCache (Batch 38)."""

from __future__ import annotations

import pytest

from cc.cache.user_profile import (
    UserProfile,
    UserProfileCache,
    extract_preferences,
)


class FakeRedis:
    """In-memory Redis for testing."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, str]] = {}
        self._ttls: dict[str, int] = {}

    def from_url(self, url: str, decode_responses: bool = True) -> "FakeRedis":
        return self

    def ping(self) -> bool:
        return True

    def hgetall(self, key: str) -> dict[str, str]:
        return self._data.get(key, {})

    def hset(self, key: str, mapping: dict[str, str] | None = None) -> None:
        if mapping:
            self._data[key] = {k: v for k, v in mapping.items() if v}

    def expire(self, key: str, ttl: int) -> None:
        self._ttls[key] = ttl

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
        self._ttls.pop(key, None)


class FakeUserProfileCache(UserProfileCache):
    """UserProfileCache with fake Redis."""

    def __init__(self, redis_url: str = "fake://", ttl: int = 604800) -> None:
        # Skip parent __init__ which tries real Redis
        self._redis_url = redis_url
        self._ttl = ttl
        self._client = FakeRedis()
        self._available = True


@pytest.fixture
def cache() -> FakeUserProfileCache:
    return FakeUserProfileCache()


class TestExtractPreferences:
    """Test preference extraction from memory content."""

    def test_language_extraction(self):
        """Extract preferred language from content."""
        prefs = extract_preferences("I prefer Python for most projects")
        assert prefs["preferred_language"] == "Python"

    def test_style_extraction(self):
        """Extract code style preference."""
        prefs = extract_preferences("I like terse code style")
        assert prefs["code_style"] == "terse"

    def test_shell_extraction(self):
        """Extract shell preference."""
        prefs = extract_preferences("I use zsh on macOS")
        assert prefs["shell"] == "zsh"

    def test_editor_extraction(self):
        """Extract editor preference."""
        prefs = extract_preferences("I code in VS Code")
        assert prefs["editor"] == "VS Code"

    def test_communication_extraction(self):
        """Extract communication language preference."""
        prefs = extract_preferences("Please respond in zh-CN")
        assert prefs["communication"] == "zh-CN"

    def test_framework_extraction(self):
        """Extract framework preference."""
        prefs = extract_preferences("We use React for frontend")
        assert prefs["framework"] == "React"

    def test_timezone_extraction(self):
        """Extract timezone from content."""
        prefs = extract_preferences("timezone: PST")
        assert prefs["timezone"] == "PST"

    def test_multiple_preferences(self):
        """Extract multiple preference fields from one content."""
        prefs = extract_preferences("I prefer Python, terse code, VS Code, zh-CN")
        assert prefs["preferred_language"] == "Python"
        assert prefs["code_style"] == "terse"
        assert prefs["editor"] == "VS Code"
        assert prefs["communication"] == "zh-CN"

    def test_no_preferences(self):
        """Content with no preference indicators returns empty dict."""
        prefs = extract_preferences("The auth module handles token validation")
        assert prefs == {}


class TestUserProfile:
    """Test UserProfile dataclass."""

    def test_to_dict_empty(self):
        """Empty profile returns empty dict."""
        profile = UserProfile()
        assert profile.to_dict() == {}

    def test_to_dict_with_fields(self):
        """Non-empty fields included in dict."""
        profile = UserProfile(preferred_language="Python", code_style="terse")
        d = profile.to_dict()
        assert d == {"preferred_language": "Python", "code_style": "terse"}

    def test_summary_empty(self):
        """Empty profile returns empty summary."""
        profile = UserProfile()
        assert profile.summary() == ""

    def test_summary_with_fields(self):
        """Profile with fields generates concise summary."""
        profile = UserProfile(
            preferred_language="Python",
            code_style="terse",
            communication="zh-CN",
        )
        summary = profile.summary()
        assert "Python" in summary
        assert "terse" in summary
        assert "zh-CN" in summary


class TestUserProfileCache:
    """Test UserProfileCache with fake Redis."""

    def test_set_and_get(self, cache):
        """Set and retrieve profile from cache."""
        profile = UserProfile(preferred_language="Python", code_style="terse")
        cache.set("alice", profile)
        result = cache.get("alice")
        assert result.preferred_language == "Python"
        assert result.code_style == "terse"

    def test_get_empty_user(self, cache):
        """Get for unknown user returns empty profile."""
        result = cache.get("unknown")
        assert result.preferred_language == ""
        assert result.summary() == ""

    def test_update_from_content(self, cache):
        """Extract and merge preferences from content."""
        # Start with empty profile
        result = cache.update_from_content("alice", "I prefer Python and terse code")
        assert result.preferred_language == "Python"
        assert result.code_style == "terse"

        # Update again — new values override
        result = cache.update_from_content("alice", "I switched to Go recently")
        assert result.preferred_language == "Go"
        assert result.code_style == "terse"  # Previous value preserved

    def test_clear(self, cache):
        """Clear removes profile from cache."""
        profile = UserProfile(preferred_language="Python")
        cache.set("alice", profile)
        cache.clear("alice")
        result = cache.get("alice")
        assert result.preferred_language == ""

    def test_available_property(self, cache):
        """Fake cache reports available."""
        assert cache.available is True

    def test_unavailable_cache(self):
        """Real cache with no Redis reports unavailable."""
        cache = UserProfileCache(redis_url="redis://nonexistent:6379/0")
        assert cache.available is False

    def test_unavailable_get_returns_empty(self):
        """get() on unavailable cache returns empty UserProfile."""
        cache = UserProfileCache(redis_url="redis://nonexistent:6379/0")
        result = cache.get("anyone")
        assert result.summary() == ""

    def test_unavailable_set_is_noop(self):
        """set() on unavailable cache is a no-op."""
        cache = UserProfileCache(redis_url="redis://nonexistent:6379/0")
        profile = UserProfile(preferred_language="Python")
        cache.set("alice", profile)  # Should not raise