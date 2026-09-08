from __future__ import annotations

from cc.compact.compact import compression_made_progress


def test_compression_progress_by_message_count() -> None:
    assert compression_made_progress(220, 180, 1000, 1000) is True


def test_compression_progress_by_token_reduction() -> None:
    assert compression_made_progress(220, 220, 288_000, 183_000) is True


def test_compression_no_progress_when_tokens_barely_change() -> None:
    assert compression_made_progress(220, 220, 1000, 980) is False
