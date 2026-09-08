"""Tests for ResilientClient retry and fallback logic."""

from __future__ import annotations

import pytest

from cc.api.resilience import LLMConfig, QPMRateLimiter, is_retryable_error


class TestIsRetryableError:
    """Tests for retryable error detection."""

    def test_rate_limit_error_is_retryable(self) -> None:
        import anthropic
        # RateLimitError is retryable
        err = anthropic.RateLimitError(
            message="rate limited",
            response=type("R", (), {"status_code": 429, "headers": {}, "request": None})(),
            body=None,
        )
        assert is_retryable_error(err) is True

    def test_api_connection_error_is_retryable(self) -> None:
        import anthropic
        err = anthropic.APIConnectionError(request=None)
        assert is_retryable_error(err) is True

    def test_auth_error_is_not_retryable(self) -> None:
        import anthropic
        err = anthropic.AuthenticationError(
            message="invalid key",
            response=type("R", (), {"status_code": 401, "headers": {}, "request": None})(),
            body=None,
        )
        assert is_retryable_error(err) is False

    def test_generic_exception_not_retryable(self) -> None:
        assert is_retryable_error(ValueError("nope")) is False


class TestLLMConfig:
    """Tests for LLMConfig defaults."""

    def test_defaults(self) -> None:
        config = LLMConfig()
        assert config.primary_model == "claude-sonnet-4-20250514"
        assert config.fallback_model is None
        assert config.max_retries == 3
        assert config.rate_limit_qpm is None

    def test_custom_values(self) -> None:
        config = LLMConfig(
            primary_model="claude-haiku-4-5-20251001",
            fallback_model="claude-sonnet-4-20250514",
            max_retries=5,
            rate_limit_qpm=60,
        )
        assert config.primary_model == "claude-haiku-4-5-20251001"
        assert config.fallback_model == "claude-sonnet-4-20250514"
        assert config.max_retries == 5
        assert config.rate_limit_qpm == 60


class TestQPMRateLimiter:
    """Tests for QPM rate limiter."""

    @pytest.mark.asyncio
    async def test_allows_within_limit(self) -> None:
        limiter = QPMRateLimiter(qpm=60)
        # Should not block for the first few calls
        for _ in range(3):
            await limiter.acquire()
        # If we got here without hanging, it works

    def test_init_with_qpm(self) -> None:
        limiter = QPMRateLimiter(qpm=120)
        assert limiter._interval == 60.0 / 120  # 0.5 seconds
