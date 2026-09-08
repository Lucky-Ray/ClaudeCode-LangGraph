"""Tests for compaction A/B framework and heuristic.

Covers: A/B measurement scenarios, heuristic strategy selection,
forced strategy override, edge cases.
"""

from __future__ import annotations

import pytest

from cc.bench.ab_compaction import (
    ABResult,
    ABReport,
    _measure_keep_last_n,
    _measure_summary_plus_last_n,
    run_ab_compaction,
)
from cc.compact.heuristic import select_strategy
from cc.session.compaction_strategies import KeepLastNStrategy, SummaryPlusLastNStrategy


class TestABResult:
    def test_to_markdown_includes_all_strategies(self):
        report = ABReport(scenario="test")
        report.add(_measure_keep_last_n())
        report.add(_measure_summary_plus_last_n())
        report.add(_measure_summary_plus_last_n(overlap_size=2))

        md = report.to_markdown()
        assert "keep_last_n" in md
        assert "summary_plus_last_n" in md
        assert "Best strategy" in md

    def test_save_creates_file(self, tmp_path):
        report = ABReport(scenario="test")
        report.add(_measure_keep_last_n())
        path = report.save(tmp_path / "ab_report.md")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Compaction A/B Report" in content


class TestABMeasurement:
    def test_keep_last_n_low_retention(self):
        result = _measure_keep_last_n(n=20, total_messages=100)
        assert result.fact_retention < 0.50  # less than 50%
        assert result.token_consumption > 0
        assert result.latency_estimate_ms < 5  # near-instant

    def test_summary_high_retention(self):
        result = _measure_summary_plus_last_n(n=20, total_messages=100, overlap_size=0)
        assert result.fact_retention >= 0.80  # >= 80%
        assert result.token_consumption > 500  # includes summary tokens

    def test_overlap_improves_retention(self):
        base = _measure_summary_plus_last_n(n=20, total_messages=100, overlap_size=0)
        overlap2 = _measure_summary_plus_last_n(n=20, total_messages=100, overlap_size=2)
        overlap5 = _measure_summary_plus_last_n(n=20, total_messages=100, overlap_size=5)

        assert overlap2.fact_retention > base.fact_retention
        assert overlap5.fact_retention >= overlap2.fact_retention

    def test_quality_score_composite(self):
        result = _measure_summary_plus_last_n(n=20, total_messages=100)
        assert 0.0 <= result.quality_score <= 1.0

    def test_run_ab_compaction_creates_report(self, tmp_path):
        path = run_ab_compaction(output_path=tmp_path / "ab.md")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "keep_last_n" in content
        assert "overlap=2" in content


class TestCompactionHeuristic:
    def test_short_conversation_uses_keep_last_n(self):
        # 25 messages, n=20 → 5 excess → keep_last_n
        strategy = select_strategy(message_count=25, n=20)
        assert isinstance(strategy, KeepLastNStrategy)

    def test_medium_conversation_uses_summary(self):
        async def summarize(msgs):
            return "Summary"

        # 35 messages, n=20 → 15 excess → summary_plus_last_n
        strategy = select_strategy(
            message_count=35, n=20, summarize_fn=summarize,
            compaction_interval=3,
        )
        assert isinstance(strategy, SummaryPlusLastNStrategy)
        assert strategy._overlap == 0  # no overlap for medium

    def test_long_conversation_uses_overlap(self):
        async def summarize(msgs):
            return "Summary"

        # 60 messages, n=20 → 40 excess → summary_plus_last_n with overlap
        strategy = select_strategy(
            message_count=60, n=20, summarize_fn=summarize,
            overlap_size=3,
        )
        assert isinstance(strategy, SummaryPlusLastNStrategy)
        assert strategy._overlap == 3

    def test_no_excess_returns_keep_last_n(self):
        # 15 messages, n=20 → no excess → keep_last_n (won't trigger)
        strategy = select_strategy(message_count=15, n=20)
        assert isinstance(strategy, KeepLastNStrategy)

    def test_force_strategy_override(self):
        async def summarize(msgs):
            return "Summary"

        # 60 messages (long), but forced to keep_last_n
        strategy = select_strategy(
            message_count=60, n=20,
            force_strategy="keep_last_n",
        )
        assert isinstance(strategy, KeepLastNStrategy)

    def test_force_summary_override(self):
        async def summarize(msgs):
            return "Summary"

        strategy = select_strategy(
            message_count=10, n=20,
            force_strategy="summary_plus_last_n",
            summarize_fn=summarize,
        )
        assert isinstance(strategy, SummaryPlusLastNStrategy)

    def test_unknown_force_falls_back(self):
        strategy = select_strategy(
            message_count=50, n=20,
            force_strategy="unknown_strategy",
        )
        assert isinstance(strategy, KeepLastNStrategy)