"""Tests for memory scope — multi-layer scope with user isolation (Batch 32)."""

from __future__ import annotations

import pytest

from cc.memory.scope import ScopeParts, build_scope, match_prefix, parse_scope, scope_layers


class TestBuildScope:
    """Test build_scope() — construct scope strings."""

    def test_single_user_mode(self):
        """user_id="" produces backward-compatible scope."""
        scope = build_scope(user_id="", cwd="/home/project/foo")
        # Should be "/{project_hash}" (16-char hash)
        assert scope.startswith("/")
        parts = scope.strip("/").split("/")
        assert len(parts) == 1
        assert len(parts[0]) == 16

    def test_multi_user_mode(self):
        """user_id="alice" produces "/alice/{project_hash}"."""
        scope = build_scope(user_id="alice", cwd="/home/project/foo")
        assert scope.startswith("/alice/")
        parts = scope.strip("/").split("/")
        assert len(parts) == 2
        assert parts[0] == "alice"
        assert len(parts[1]) == 16

    def test_same_cwd_same_hash(self):
        """Same cwd always produces same project_hash."""
        s1 = build_scope(user_id="alice", cwd="/same/path")
        s2 = build_scope(user_id="alice", cwd="/same/path")
        assert s1 == s2

    def test_different_cwd_different_hash(self):
        """Different cwd produces different project_hash."""
        s1 = build_scope(user_id="alice", cwd="/path/a")
        s2 = build_scope(user_id="alice", cwd="/path/b")
        assert s1 != s2


class TestParseScope:
    """Test parse_scope() — decompose scope strings."""

    def test_single_component(self):
        """"/proj1" → user_id="", project_hash="proj1"."""
        result = parse_scope("/f8a3b2c1")
        assert result.user_id == ""
        assert result.project_hash == "f8a3b2c1"
        assert result.raw == "/f8a3b2c1"

    def test_two_components(self):
        """"/alice/proj1" → user_id="alice", project_hash="proj1"."""
        result = parse_scope("/alice/proj1")
        assert result.user_id == "alice"
        assert result.project_hash == "proj1"
        assert result.raw == "/alice/proj1"


class TestMatchPrefix:
    """Test match_prefix() — scope prefix matching."""

    def test_exact_match(self):
        """Same scope matches."""
        assert match_prefix("/alice/proj1", "/alice/proj1") is True

    def test_user_prefix_match(self):
        """"/alice" matches "/alice/proj1" and "/alice/proj2"."""
        assert match_prefix("/alice/proj1", "/alice") is True
        assert match_prefix("/alice/proj2", "/alice") is True

    def test_cross_user_no_match(self):
        """alice can't see bob's memories."""
        assert match_prefix("/bob/proj1", "/alice") is False
        assert match_prefix("/bob/proj2", "/alice") is False

    def test_global_match(self):
        """"/" matches everything."""
        assert match_prefix("/alice/proj1", "/") is True
        assert match_prefix("/bob/proj2", "/") is True
        assert match_prefix("/f8a3b2c1", "/") is True

    def test_no_partial_hash_match(self):
        """"/alice/proj" does NOT match "/alice/proj1" — hash must be full."""
        # Prefix match requires the query to be a *path segment* prefix
        # "/alice/proj" is NOT a prefix of "/alice/proj1" (different hash)
        assert match_prefix("/alice/proj1", "/alice/proj") is False


class TestScopeLayers:
    """Test scope_layers() — hierarchical decomposition."""

    def test_two_component_layers(self):
        """"/alice/proj1" → ["/alice/proj1", "/alice", "/"]."""
        layers = scope_layers("/alice/proj1")
        assert layers == ["/alice/proj1", "/alice", "/"]

    def test_single_component_layers(self):
        """"/proj1" → ["/proj1", "/"]."""
        layers = scope_layers("/proj1")
        assert layers == ["/proj1", "/"]

    def test_layers_order(self):
        """Layers are ordered from most specific to most general."""
        layers = scope_layers("/alice/proj1")
        assert layers[0] == "/alice/proj1"  # project-specific
        assert layers[1] == "/alice"          # user-specific
        assert layers[2] == "/"               # global


class TestIsolation:
    """Test end-to-end user isolation scenarios."""

    def test_alice_cannot_see_bob(self):
        """Alice's prefix match doesn't match bob's scope."""
        alice_scope = build_scope(user_id="alice", cwd="/project/app")
        bob_scope = build_scope(user_id="bob", cwd="/project/app")
        assert not match_prefix(bob_scope, alice_scope.split("/")[0] + "/" + alice_scope.split("/")[1])
        # Simpler: alice's user-level scope
        alice_user_scope = "/" + parse_scope(alice_scope).user_id
        assert not match_prefix(bob_scope, alice_user_scope)

    def test_same_user_cross_project(self):
        """Same user can see memories across projects (via user-level scope)."""
        alice_proj1 = build_scope(user_id="alice", cwd="/proj1")
        alice_proj2 = build_scope(user_id="alice", cwd="/proj2")
        alice_user_scope = "/alice"
        assert match_prefix(alice_proj1, alice_user_scope) is True
        assert match_prefix(alice_proj2, alice_user_scope) is True

    def test_single_user_backward_compat(self):
        """user_id="" produces scope compatible with pre-Batch-32 format."""
        scope = build_scope(user_id="", cwd="/project/app")
        parsed = parse_scope(scope)
        assert parsed.user_id == ""
        # Scope has only one component (project_hash)
        assert "/" not in scope.strip("/")


class TestConfig:
    """Test config integration for user_id and scope_strategy."""

    def test_default_user_id_empty(self):
        """Default user_id is empty (single-user mode)."""
        from cc.config import get_config, reset_config
        reset_config()
        cfg = get_config()
        assert cfg.user_id == ""

    def test_env_user_id(self):
        """CC_USER_ID env var sets user_id."""
        import os
        os.environ["CC_USER_ID"] = "alice"
        from cc.config import get_config, reset_config
        reset_config()
        cfg = get_config()
        assert cfg.user_id == "alice"
        del os.environ["CC_USER_ID"]
        reset_config()

    def test_scope_strategy_options(self):
        """scope_strategy has two options: cwd_only and user_cwd."""
        from cc.config import get_config, reset_config
        reset_config()
        cfg = get_config()
        assert cfg.scope_strategy == "cwd_only"