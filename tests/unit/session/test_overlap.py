"""Tests for compaction overlap and interval features.

Verifies that SummaryPlusLastNStrategy correctly:
- Uses compaction_interval to batch compaction calls
- Uses overlap_size to include tail-head messages in summarization input
- Handles edge cases (0 overlap, interval > excess, etc.)
"""

from __future__ import annotations

import pytest

from cc.session.compaction_strategies import KeepLastNStrategy, SummaryPlusLastNStrategy
from cc.session.base import SessionData


def _make_session(messages: list[str], session_id: str = "test") -> SessionData:
    """Create a SessionData with simple text messages."""
    from cc.models.messages import UserMessage

    return SessionData(
        session_id=session_id,
        messages=[UserMessage(content=m) for m in messages],
        metadata={},
        created_at=0.0,
        updated_at=0.0,
    )


class TestKeepLastNStrategy:
    def test_should_compact_when_excess(self):
        strategy = KeepLastNStrategy(n=5)
        data = _make_session(["m"] * 12)
        assert strategy.should_compact(data) is True

    def test_should_not_compact_when_below_threshold(self):
        strategy = KeepLastNStrategy(n=5)
        data = _make_session(["m"] * 8)
        assert strategy.should_compact(data) is False

    @pytest.mark.asyncio
    async def test_compact_keeps_last_n(self):
        strategy = KeepLastNStrategy(n=5)
        data = _make_session([f"msg_{i}" for i in range(15)])
        result = await strategy.compact(data)
        assert result.message_count == 5
        # Should keep the last 5 messages
        contents = [m.content for m in result.messages]
        assert contents == [f"msg_{i}" for i in range(10, 15)]


class TestSummaryPlusLastNInterval:
    def test_interval_1_compacts_immediately(self):
        strategy = SummaryPlusLastNStrategy(n=5, compaction_interval=1)
        data = _make_session(["m"] * 8)  # 3 excess
        assert strategy.should_compact(data) is True  # 3 >= 1

    def test_interval_3_defers_until_enough_excess(self):
        strategy = SummaryPlusLastNStrategy(n=5, compaction_interval=3)
        data = _make_session(["m"] * 7)  # 2 excess
        assert strategy.should_compact(data) is False  # 2 < 3

        data2 = _make_session(["m"] * 8)  # 3 excess
        assert strategy.should_compact(data2) is True  # 3 >= 3

    def test_interval_5_requires_more_excess(self):
        strategy = SummaryPlusLastNStrategy(n=10, compaction_interval=5)
        data = _make_session(["m"] * 13)  # 3 excess
        assert strategy.should_compact(data) is False

        data2 = _make_session(["m"] * 15)  # 5 excess
        assert strategy.should_compact(data2) is True

    @pytest.mark.asyncio
    async def test_compact_with_interval_respects_threshold(self):
        async def summarize(msgs):
            return f"Summary of {len(msgs)} messages"

        strategy = SummaryPlusLastNStrategy(
            n=5,
            summarize_fn=summarize,
            compaction_interval=3,
        )
        # 3 excess = exactly at interval threshold
        data = _make_session([f"msg_{i}" for i in range(8)])
        assert strategy.should_compact(data)
        result = await strategy.compact(data)
        assert result.message_count == 5
        assert "compaction_summary" in result.metadata


class TestSummaryPlusLastNOverlap:
    @pytest.mark.asyncio
    async def test_overlap_includes_tail_head_in_input(self):
        """Verify overlap messages are included in summarization input
        but NOT removed from the result."""
        received_input = []

        async def summarize(msgs):
            received_input.extend(msgs)
            return f"Summary of {len(msgs)} messages"

        strategy = SummaryPlusLastNStrategy(
            n=3,
            summarize_fn=summarize,
            overlap_size=2,
            compaction_interval=1,
        )
        # 7 messages total: 4 old + 3 keep
        # With overlap=2: summarize gets 4 old + 2 overlap from tail = 6
        data = _make_session([f"msg_{i}" for i in range(7)])
        result = await strategy.compact(data)

        # Summarization input should include overlap
        assert len(received_input) == 6  # 4 old + 2 overlap

        # But result should only keep last 3 (overlap NOT removed)
        assert result.message_count == 3

    @pytest.mark.asyncio
    async def test_zero_overlap_no_extra_input(self):
        received_input = []

        async def summarize(msgs):
            received_input.extend(msgs)
            return "Summary"

        strategy = SummaryPlusLastNStrategy(
            n=3,
            summarize_fn=summarize,
            overlap_size=0,
        )
        data = _make_session([f"msg_{i}" for i in range(7)])
        result = await strategy.compact(data)

        # No overlap: summarize gets only 4 old messages
        assert len(received_input) == 4

        # Result keeps last 3
        assert result.message_count == 3

    @pytest.mark.asyncio
    async def test_overlap_larger_than_keep_cap(self):
        """overlap_size larger than n should be capped to n."""
        received_input = []

        async def summarize(msgs):
            received_input.extend(msgs)
            return "Summary"

        strategy = SummaryPlusLastNStrategy(
            n=3,
            summarize_fn=summarize,
            overlap_size=10,  # larger than n=3
        )
        data = _make_session([f"msg_{i}" for i in range(7)])
        result = await strategy.compact(data)

        # overlap capped: 4 old + 3 overlap (capped to n) = 7
        assert len(received_input) == 7

        # Result still keeps last 3
        assert result.message_count == 3

    @pytest.mark.asyncio
    async def test_no_summarize_fn_falls_back_to_truncation(self):
        strategy = SummaryPlusLastNStrategy(
            n=3,
            summarize_fn=None,  # no LLM summary
            overlap_size=2,
        )
        data = _make_session([f"msg_{i}" for i in range(7)])
        result = await strategy.compact(data)

        # Falls back to simple truncation, no summary in metadata
        assert result.message_count == 3
        assert "compaction_summary" not in result.metadata


class TestSummaryPlusLastNEdgeCases:
    def test_below_threshold_never_compacts(self):
        strategy = SummaryPlusLastNStrategy(n=10, compaction_interval=5)
        data = _make_session(["m"] * 10)
        assert strategy.should_compact(data) is False

    @pytest.mark.asyncio
    async def test_exactly_at_threshold_compacts(self):
        async def summarize(msgs):
            return "Summary"

        strategy = SummaryPlusLastNStrategy(
            n=3,
            summarize_fn=summarize,
            compaction_interval=1,
        )
        data = _make_session([f"msg_{i}" for i in range(4)])  # 1 excess
        assert strategy.should_compact(data)
        result = await strategy.compact(data)
        assert result.message_count == 3