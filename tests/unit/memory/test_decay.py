"""Tests for memory decay — time-based scoring and soft-delete (Batch 39)."""

from __future__ import annotations

from datetime import datetime, timedelta, UTC

import pytest

from cc.memory.decay import decay_factor, should_soft_delete, decay_cleanup, TYPE_HALF_LIVES
from cc.memory.ranker import apply_decay


class TestDecayFactor:
    """Test decay_factor — exponential time decay scoring."""

    def test_recent_memory_high_factor(self):
        """Recently used memory has factor near 1.0."""
        now = datetime.now(UTC)
        factor = decay_factor(now, "project")
        assert factor > 0.95

    def test_half_life_exact(self):
        """Memory at exactly half-life age has factor ≈ 0.5."""
        now = datetime.now(UTC)
        half_life = TYPE_HALF_LIVES["project"]  # 30 days
        last_used = now - timedelta(days=half_life)
        factor = decay_factor(last_used, "project")
        assert abs(factor - 0.5) < 0.05

    def test_old_memory_low_factor(self):
        """90-day-old project memory has low factor (half-life=30)."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=90)
        factor = decay_factor(last_used, "project")
        assert factor < 0.15

    def test_user_type_longer_half_life(self):
        """User memory decays slower than project (half-life=90 vs 30)."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=45)
        project_factor = decay_factor(last_used, "project")
        user_factor = decay_factor(last_used, "user")
        assert user_factor > project_factor

    def test_reference_type_stable(self):
        """Reference memory decays slowest (half-life=180)."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=90)
        ref_factor = decay_factor(last_used, "reference")
        proj_factor = decay_factor(last_used, "project")
        assert ref_factor > proj_factor

    def test_string_last_used(self):
        """String datetime input works correctly."""
        now = datetime.now(UTC)
        last_used_str = now.isoformat()
        factor = decay_factor(last_used_str, "project")
        assert factor > 0.95

    def test_none_last_used(self):
        """None last_used_at returns moderate factor (0.5)."""
        factor = decay_factor(None, "project")
        assert factor == 0.5

    def test_invalid_string(self):
        """Invalid datetime string returns moderate factor."""
        factor = decay_factor("not-a-date", "project")
        assert factor == 0.5


class TestShouldSoftDelete:
    """Test should_soft_delete — staleness threshold check."""

    def test_recent_not_stale(self):
        """Recently used memory is not stale."""
        now = datetime.now(UTC)
        assert not should_soft_delete(now, "project")

    def test_old_project_stale(self):
        """Project memory older than 180 days is stale."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=200)
        assert should_soft_delete(last_used, "project")

    def test_old_user_not_stale(self):
        """User memory within 365 days is not stale."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=300)
        assert not should_soft_delete(last_used, "user")

    def test_very_old_user_stale(self):
        """User memory older than 365 days is stale."""
        now = datetime.now(UTC)
        last_used = now - timedelta(days=400)
        assert should_soft_delete(last_used, "user")

    def test_none_not_stale(self):
        """None last_used_at — don't delete (unknown age)."""
        assert not should_soft_delete(None, "project")

    def test_invalid_string_not_stale(self):
        """Invalid datetime string — don't delete."""
        assert not should_soft_delete("not-a-date", "project")


class TestApplyDecay:
    """Test apply_decay — ranker integration with time factor."""

    def test_recent_results_unchanged(self):
        """Recent memories (last_used_at=now) have minimal distance change."""
        now_str = datetime.now(UTC).isoformat()
        results = [
            {"id": "d1", "content": "test", "distance": 0.2,
             "metadata": {"type": "project", "last_used_at": now_str}},
        ]
        adjusted = apply_decay(results, decay_enabled=True)
        assert len(adjusted) == 1
        # Recent memory: distance should barely change
        assert adjusted[0]["distance"] < 0.25

    def test_old_results_distance_increased(self):
        """Old memories get increased distance (lower relevance)."""
        old_time = (datetime.now(UTC) - timedelta(days=90)).isoformat()
        results = [
            {"id": "d1", "content": "test", "distance": 0.2,
             "metadata": {"type": "project", "last_used_at": old_time}},
        ]
        adjusted = apply_decay(results, decay_enabled=True)
        # Old memory: distance should increase significantly
        assert adjusted[0]["distance"] > 0.2

    def test_decay_disabled(self):
        """When decay_enabled=False, distances unchanged."""
        old_time = (datetime.now(UTC) - timedelta(days=90)).isoformat()
        results = [
            {"id": "d1", "content": "test", "distance": 0.2,
             "metadata": {"type": "project", "last_used_at": old_time}},
        ]
        adjusted = apply_decay(results, decay_enabled=False)
        assert adjusted[0]["distance"] == 0.2

    def test_sorted_by_adjusted_distance(self):
        """Results sorted by adjusted distance (ascending)."""
        now_str = datetime.now(UTC).isoformat()
        old_time = (datetime.now(UTC) - timedelta(days=90)).isoformat()
        results = [
            {"id": "old", "content": "old", "distance": 0.1,
             "metadata": {"type": "project", "last_used_at": old_time}},
            {"id": "new", "content": "new", "distance": 0.3,
             "metadata": {"type": "project", "last_used_at": now_str}},
        ]
        adjusted = apply_decay(results, decay_enabled=True)
        # New memory with higher original distance should rank first
        # because old memory's distance was increased by decay
        assert adjusted[0]["id"] == "new"

    def test_no_last_used_at_skipped(self):
        """Memories without last_used_at are not decay-adjusted."""
        results = [
            {"id": "d1", "content": "test", "distance": 0.2,
             "metadata": {"type": "project"}},
        ]
        adjusted = apply_decay(results, decay_enabled=True)
        assert adjusted[0]["distance"] == 0.2

    def test_decay_factor_in_metadata(self):
        """Decay factor is added to result metadata."""
        old_time = (datetime.now(UTC) - timedelta(days=45)).isoformat()
        results = [
            {"id": "d1", "content": "test", "distance": 0.2,
             "metadata": {"type": "project", "last_used_at": old_time}},
        ]
        adjusted = apply_decay(results, decay_enabled=True)
        assert "decay_factor" in adjusted[0]


class TestDecayCleanup:
    """Test decay_cleanup — background stale memory marking."""

    def test_no_db_session(self):
        """No DB session returns empty result."""
        result = decay_cleanup(db_session=None)
        assert result["marked"] == 0
        assert result["total_scanned"] == 0

    def test_dry_run_no_changes(self):
        """Dry run reports counts without actual updates."""
        result = decay_cleanup(db_session=None, dry_run=True)
        assert result["marked"] == 0