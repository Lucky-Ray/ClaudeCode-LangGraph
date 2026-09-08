"""Tool result limiter — prevents large tool outputs from consuming context window.

Inspired by NS (noos) NOOS_TOOL_RESULT_LIMIT_MODE. Provides configurable
truncation strategies for tool results before they are sent back to the LLM.

Usage:
    from cc.tools.result_limiter import limit_tool_result

    result = limit_tool_result(raw_output, max_chars=50_000, mode="head_tail")
"""

from __future__ import annotations

from typing import Literal


def limit_tool_result(
    result: str,
    max_chars: int = 50_000,
    mode: Literal["truncate", "head_tail"] = "head_tail",
) -> str:
    """Limit tool result length to prevent context window overflow.

    Args:
        result: Raw tool output string.
        max_chars: Maximum allowed characters (default 50k).
        mode: Truncation strategy:
            - "truncate": Keep first max_chars characters.
            - "head_tail": Keep first half + last half, omit middle.

    Returns:
        Original result if within limit, truncated version otherwise.
    """
    if len(result) <= max_chars:
        return result

    total = len(result)
    omitted = total - max_chars

    if mode == "truncate":
        return (
            result[:max_chars]
            + f"\n\n... [truncated: showing {max_chars:,} of {total:,} chars, "
            f"{omitted:,} chars omitted]"
        )

    # head_tail: preserve both beginning and end
    half = max_chars // 2
    return (
        result[:half]
        + f"\n\n... [{omitted:,} chars omitted from middle of {total:,} total] ...\n\n"
        + result[-half:]
    )
