"""Anthropic API client factory.

Corresponds to TS: services/api/client.ts.
"""

from __future__ import annotations

import os
from typing import Any

import anthropic

from cc.utils.errors import ConfigError


def create_client(
    api_key: str | None = None,
    base_url: str | None = None,
) -> anthropic.AsyncAnthropic:
    """Create an async Anthropic client.

    Corresponds to TS: services/api/client.ts client creation.

    Args:
        api_key: API key. Falls back to ANTHROPIC_API_KEY env var.
        base_url: Optional base URL override.

    Returns:
        Configured AsyncAnthropic client.

    Raises:
        ConfigError: If no API key is available.
    """
    resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not resolved_key:
        raise ConfigError(
            "No API key found. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN environment variable, or pass api_key parameter."
        )

    if base_url:
        return anthropic.AsyncAnthropic(api_key=resolved_key, base_url=base_url)
    return anthropic.AsyncAnthropic(api_key=resolved_key)


def create_openai_client(
    api_key: str | None = None,
    base_url: str | None = None,
) -> Any:
    """Create an async OpenAI-compatible client (DeepSeek, Kimi, vLLM, ...).

    The ``openai`` SDK is an optional dependency, imported lazily so that
    importing this module never requires it.

    Args:
        api_key: API key. Falls back to OPENAI_API_KEY, then the Anthropic
            auth env vars (handy when a single token drives a proxy).
        base_url: OpenAI-compatible endpoint. Falls back to OPENAI_BASE_URL.

    Returns:
        Configured ``openai.AsyncOpenAI`` client.

    Raises:
        ConfigError: If the SDK is missing or no API key is available.
    """
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - exercised only without the SDK
        raise ConfigError(
            "OpenAI-compatible provider requires the 'openai' package. "
            "Install with: pip install openai"
        ) from exc

    resolved_key = (
        api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )
    if not resolved_key:
        raise ConfigError(
            "No API key found. Set OPENAI_API_KEY (or pass api_key) for the "
            "OpenAI-compatible provider."
        )

    resolved_base = base_url or os.environ.get("OPENAI_BASE_URL")
    kwargs: dict[str, Any] = {"api_key": resolved_key}
    if resolved_base:
        kwargs["base_url"] = resolved_base
    return openai.AsyncOpenAI(**kwargs)


def create_gemini_client(
    api_key: str | None = None,
    model: str | None = None,
) -> Any:
    """Create an async client for Google Gemini via its OpenAI-compatible endpoint.

    Gemini exposes ``https://generativelanguage.googleapis.com/v1beta/openai/``
    which accepts the standard OpenAI chat-completions protocol, so we reuse
    the ``openai`` SDK with a custom ``base_url``.

    Args:
        api_key: Gemini API key. Falls back to GEMINI_API_KEY env var.
        model: Optional model name (for documentation; actual model is
            passed at call time by ResilientClient).

    Returns:
        Configured ``openai.AsyncOpenAI`` pointing at the Gemini endpoint.

    Raises:
        ConfigError: If the SDK is missing or no API key is available.
    """
    try:
        import openai
    except ImportError as exc:  # pragma: no cover
        raise ConfigError(
            "Gemini provider requires the 'openai' package (for its OpenAI-compatible endpoint). "
            "Install with: pip install openai"
        ) from exc

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        raise ConfigError(
            "No Gemini API key found. Set GEMINI_API_KEY environment variable "
            "or pass api_key parameter."
        )

    return openai.AsyncOpenAI(
        api_key=resolved_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
