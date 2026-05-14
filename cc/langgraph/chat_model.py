"""ChatAnthropic model factory and streaming bridge."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from langchain_anthropic import ChatAnthropic

logger = logging.getLogger(__name__)


def create_chat_model(
    api_key: str,
    model: str = "claude-sonnet-4-20250514",
    base_url: str | None = None,
    max_tokens: int = 16384,
    temperature: float = 1.0,
) -> ChatAnthropic:
    """Create a ChatAnthropic instance with default configuration.

    Replaces the manual AsyncAnthropic client + stream_response() pattern.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "streaming": True,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return ChatAnthropic(**kwargs)
