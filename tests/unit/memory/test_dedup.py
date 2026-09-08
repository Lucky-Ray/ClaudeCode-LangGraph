"""Tests for dedup, conflict resolution, invalidation, and orphan cleanup (Batch 33)."""

from __future__ import annotations

import pytest

from cc.memory.deduplicator import (
    ConflictResolution,
    compute_content_hash,
    compute_entry_id,
    detect_conflict,
    is_duplicate,
)
from cc.memory.scope import build_scope
from cc.cache.invalidation import InvalidationCoordinator, get_invalidation_coordinator, set_invalidation_coordinator


class TestContentHash:
    """Test compute_content_hash — SHA256[:16] of content."""

    def test_same_content_same_hash(self):
        assert compute_content_hash("hello") == compute_content_hash("hello")

    def test_different_content_different_hash(self):
        assert compute_content_hash("hello") != compute_content_hash("world")

    def test_empty_content(self):
        h = compute_content_hash("")
        assert len(h) == 16


class TestEntryId:
    """Test compute_entry_id — SHA256[:16] of scope+name+type."""

    def test_same_components_same_id(self):
        assert compute_entry_id("/proj", "foo", "user") == compute_entry_id("/proj", "foo", "user")

    def test_different_type_different_id(self):
        assert compute_entry_id("/proj", "foo", "user") != compute_entry_id("/proj", "foo", "project")


class TestDetectConflict:
    """Test detect_conflict — (name, type) collision resolution."""

    def test_same_name_type_keep_new(self):
        """Same name+type → KEEP_NEW (overwrite)."""
        new = {"name": "auth_rewrite", "type": "project"}
        from cc.memory.metadata_schema import MemoryMetadata
        existing = MemoryMetadata(
            id="x", name="auth_rewrite", type="project",
            scope="/proj", content_hash="h", file_path="/foo",
        )
        result = detect_conflict(new, existing)
        assert result == ConflictResolution.KEEP_NEW

    def test_different_name_merge(self):
        """Different name → MERGE (keep both)."""
        new = {"name": "auth_v2", "type": "project"}
        from cc.memory.metadata_schema import MemoryMetadata
        existing = MemoryMetadata(
            id="x", name="auth_rewrite", type="project",
            scope="/proj", content_hash="h", file_path="/foo",
        )
        result = detect_conflict(new, existing)
        assert result == ConflictResolution.MERGE


class TestIsDuplicate:
    """Test is_duplicate — two-level dedup check."""

    @pytest.mark.asyncio
    async def test_no_backend_no_duplicate(self):
        """Without db/vector backend, returns (False, None)."""
        result = await is_duplicate("new content", "/proj")
        assert result == (False, None)


class TestInvalidationCoordinator:
    """Test InvalidationCoordinator — event-based cache invalidation."""

    def test_register_and_fire(self):
        """Register callback → fire event → callback called."""
        coordinator = InvalidationCoordinator()
        called_with = []
        coordinator.register("clear", lambda session_id="": called_with.append(session_id))
        coordinator.on_clear(session_id="abc")
        assert called_with == ["abc"]

    def test_multiple_callbacks(self):
        """Multiple callbacks for same event all get called."""
        coordinator = InvalidationCoordinator()
        results = []
        coordinator.register("clear", lambda session_id="": results.append(f"cb1:{session_id}"))
        coordinator.register("clear", lambda session_id="": results.append(f"cb2:{session_id}"))
        coordinator.on_clear(session_id="abc")
        assert len(results) == 2

    def test_unregister(self):
        """Unregistered callback no longer gets called."""
        coordinator = InvalidationCoordinator()
        results = []
        cb = lambda session_id="": results.append(session_id)  # noqa: E731
        coordinator.register("clear", cb)
        coordinator.unregister("clear", cb)
        coordinator.on_clear(session_id="abc")
        assert results == []

    def test_fire_unknown_event(self):
        """Firing event with no callbacks is safe."""
        coordinator = InvalidationCoordinator()
        coordinator.on_clear(session_id="abc")  # No crash

    def test_callback_exception_does_not_crash(self):
        """Failing callback doesn't prevent other callbacks."""
        coordinator = InvalidationCoordinator()
        results = []
        coordinator.register("clear", lambda session_id="": results.append("good"))
        def _failing(session_id=""):
            raise ValueError("fail")
        coordinator.register("clear", _failing)
        coordinator.register("clear", lambda session_id="": results.append("also_good"))
        coordinator.on_clear(session_id="abc")
        assert "good" in results
        assert "also_good" in results

    def test_delete_session_event(self):
        """on_delete_session fires registered callbacks."""
        coordinator = InvalidationCoordinator()
        results = []
        coordinator.register("delete_session", lambda session_id="": results.append(session_id))
        coordinator.on_delete_session(session_id="xyz")
        assert results == ["xyz"]

    def test_global_singleton(self):
        """get/set_invalidation_coordinator manages global singleton."""
        original = get_invalidation_coordinator()
        coordinator = InvalidationCoordinator()
        set_invalidation_coordinator(coordinator)
        assert get_invalidation_coordinator() is coordinator
        set_invalidation_coordinator(original)