"""LLM resilience layer — retry, fallback, rate limiting.

Inspired by NooS FallbackLLMWrapper. Wraps the Anthropic client to provide:
1. Automatic retry with exponential backoff for transient errors
2. Fallback to a secondary model when primary is overloaded
3. Optional QPM (queries per minute) rate limiting

Usage:
    from cc.api.resilience import ResilientClient, LLMConfig

    config = LLMConfig(
        primary_model="claude-sonnet-4-20250514",
        fallback_model="claude-haiku-4-5-20251001",
    )
    client = ResilientClient(anthropic_client, config)

    async for event in client.stream(messages=..., system=...):
        ...
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anthropic

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from cc.core.events import QueryEvent

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for resilient LLM client."""

    primary_model: str = "claude-sonnet-4-20250514"
    fallback_model: str | None = None
    max_retries: int = 3
    base_retry_delay: float = 1.0
    max_retry_delay: float = 30.0
    rate_limit_qpm: int | None = None  # None = unlimited
    provider: str = "anthropic"  # "anthropic" | "openai"


def is_retryable_error(error: Exception) -> bool:
    """Determine if an error is transient and worth retrying.

    Covers Anthropic-specific errors:
    - 429: Rate limited
    - 529: Overloaded
    - 500/502/503: Server errors
    - Connection errors
    """
    if isinstance(error, anthropic.APIStatusError):
        if error.status_code in (429, 529, 500, 502, 503):
            return True
        # Check for overloaded_error type in body
        if hasattr(error, "body") and isinstance(error.body, dict):
            error_info = error.body.get("error", {})
            if isinstance(error_info, dict):
                return error_info.get("type") == "overloaded_error"
        return False

    if isinstance(error, anthropic.APIConnectionError):
        return True

    # Generic network errors
    if isinstance(error, (TimeoutError, ConnectionError, OSError)):
        return True

    # OpenAI-compatible provider errors (optional dependency, lazy import)
    try:
        import openai

        if isinstance(error, openai.APIStatusError):
            return getattr(error, "status_code", 0) in (429, 529, 500, 502, 503)
        if isinstance(error, openai.APIConnectionError):
            return True
    except Exception:  # noqa: BLE001 - openai not installed or unexpected shape
        pass

    return False


class QPMRateLimiter:
    """Async rate limiter based on queries per minute.

    Uses a sliding window approach with asyncio.
    """

    def __init__(self, qpm: int) -> None:
        self._qpm = qpm
        self._interval = 60.0 / qpm
        self._last_call: float = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a slot is available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._interval:
                await asyncio.sleep(self._interval - elapsed)
            self._last_call = time.monotonic()


class ResilientClient:
    """Wraps Anthropic client with retry, fallback, and rate limiting.

    Drop-in enhancement: call client.stream(...) instead of stream_response(raw_client, ...).
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic | Any,
        config: LLMConfig | None = None,
        router: Any | None = None,
    ) -> None:
        self._client = client
        self._config = config or LLMConfig()
        self._rate_limiter: QPMRateLimiter | None = None
        self._router = router  # Optional ModelRouter

        if self._config.rate_limit_qpm:
            self._rate_limiter = QPMRateLimiter(self._config.rate_limit_qpm)

    @property
    def raw_client(self) -> Any:
        """Access the underlying provider client (Anthropic or OpenAI) for non-streaming use."""
        return self._client

    def _stream_once(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        max_tokens: int,
        thinking: dict[str, Any] | None,
    ) -> AsyncIterator[QueryEvent]:
        """Dispatch a single streaming attempt to the configured provider.

        Returns the provider's async generator (anthropic or openai-compatible),
        both of which yield the same ``QueryEvent`` types with
        ``raise_on_error=True`` so the retry/fallback loop can catch failures.
        """
        if self._config.provider == "openai":
            from cc.api.openai_compat import stream_response_openai

            return stream_response_openai(
                self._client,
                messages=messages,
                system=system,
                tools=tools,
                model=model,
                max_tokens=max_tokens,
                reasoning=thinking,
                raise_on_error=True,
            )

        from cc.api.claude import stream_response

        return stream_response(
            self._client,
            messages=messages,
            system=system,
            tools=tools,
            model=model,
            max_tokens=max_tokens,
            thinking=thinking,
            raise_on_error=True,
        )

    async def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 16384,
        thinking: dict[str, Any] | None = None,
    ) -> AsyncIterator[QueryEvent]:
        """Stream with automatic retry and fallback.

        Tries primary model first. On retryable failure, retries with backoff.
        After max_retries, falls back to fallback_model if configured.
        """
        from cc.tracing.span import SpanContext, _emit_span, _exporters

        effective_model = model or self._config.primary_model

        # If a router is configured, let it override the model selection
        if self._router is not None and not model:
            try:
                from cc.api.router import ModelProfile

                profile = self._router.select(
                    task_hint=thinking.get("task_hint", "") if isinstance(thinking, dict) else "",
                    estimated_tokens=sum(len(str(m)) for m in messages) // 4,
                )
                effective_model = profile.name
                logger.debug("Router selected model: %s", effective_model)
            except Exception as e:  # noqa: BLE001
                logger.debug("Router selection failed, using default: %s", e)

        for attempt in range(self._config.max_retries + 1):
            if self._rate_limiter:
                await self._rate_limiter.acquire()

            try:
                async for event in self._stream_once(
                    messages=messages,
                    system=system,
                    tools=tools,
                    model=effective_model,
                    max_tokens=max_tokens,
                    thinking=thinking,
                ):
                    yield event
                return  # Success
            except Exception as e:
                if not is_retryable_error(e):
                    raise

                if attempt < self._config.max_retries:
                    delay = min(
                        self._config.base_retry_delay * (2 ** attempt),
                        self._config.max_retry_delay,
                    )
                    logger.warning(
                        "LLM call failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1, self._config.max_retries, delay, e,
                    )
                    await asyncio.sleep(delay)
                else:
                    # All retries exhausted — try fallback
                    if self._config.fallback_model and effective_model != self._config.fallback_model:
                        logger.warning(
                            "Primary model %s exhausted retries, falling back to %s",
                            effective_model, self._config.fallback_model,
                        )
                        # Record fallback event in tracing
                        if _exporters:
                            span = SpanContext(
                                name="llm.fallback",
                                attributes={
                                    "primary_model": effective_model,
                                    "fallback_model": self._config.fallback_model,
                                    "reason": str(e),
                                },
                            )
                            import time as _time
                            span.end_time = _time.perf_counter()
                            _emit_span(span)

                        # One attempt with fallback model (no further retries)
                        if self._rate_limiter:
                            await self._rate_limiter.acquire()

                        async for event in self._stream_once(
                            messages=messages,
                            system=system,
                            tools=tools,
                            model=self._config.fallback_model,
                            max_tokens=max_tokens,
                            thinking=thinking,
                        ):
                            yield event
                        return
                    else:
                        raise
