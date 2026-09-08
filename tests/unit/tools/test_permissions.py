"""Tests for the tool permission system."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest


class TestPermissionPolicy:
    """Test PermissionPolicy decision logic."""

    def test_empty_policy_allows_all(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy()
        assert policy.check("bash") == "allow"
        assert policy.check("read_file") == "allow"

    def test_denylist_blocks_tool(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy(denylist=["bash", "file_write"])
        assert policy.check("bash") == "deny"
        assert policy.check("file_write") == "deny"
        assert policy.check("read_file") == "allow"

    def test_allowlist_restricts_to_listed(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy(allowlist=["read_file", "grep"])
        assert policy.check("read_file") == "allow"
        assert policy.check("grep") == "allow"
        assert policy.check("bash") == "deny"

    def test_denylist_takes_priority_over_allowlist(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy(allowlist=["bash", "read_file"], denylist=["bash"])
        assert policy.check("bash") == "deny"
        assert policy.check("read_file") == "allow"

    def test_require_approval_returns_approve(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy(require_approval_for=["file_write"])
        assert policy.check("file_write") == "approve"
        assert policy.check("read_file") == "allow"

    def test_denylist_overrides_approval(self) -> None:
        from cc.tools.permissions import PermissionPolicy

        policy = PermissionPolicy(denylist=["bash"], require_approval_for=["bash"])
        assert policy.check("bash") == "deny"


class TestStaticPermissionManager:
    """Test StaticPermissionManager."""

    @pytest.mark.asyncio
    async def test_allow_with_empty_policy(self) -> None:
        from cc.tools.permissions import PermissionPolicy, StaticPermissionManager

        mgr = StaticPermissionManager(PermissionPolicy())
        decision = await mgr.check_permission("bash", {"command": "ls"})
        assert decision == "allow"

    @pytest.mark.asyncio
    async def test_deny_with_denylist(self) -> None:
        from cc.tools.permissions import PermissionPolicy, StaticPermissionManager

        mgr = StaticPermissionManager(PermissionPolicy(denylist=["bash"]))
        decision = await mgr.check_permission("bash", {"command": "rm -rf /"})
        assert decision == "deny"

    @pytest.mark.asyncio
    async def test_approve_with_require_approval(self) -> None:
        from cc.tools.permissions import PermissionPolicy, StaticPermissionManager

        mgr = StaticPermissionManager(PermissionPolicy(require_approval_for=["file_write"]))
        decision = await mgr.check_permission("file_write", {"path": "/etc/passwd"})
        assert decision == "approve"

    def test_from_config(self) -> None:
        from cc.tools.permissions import StaticPermissionManager

        cfg = MagicMock()
        cfg.tools_allowlist = ["read_file", "grep"]
        cfg.tools_denylist = ["bash"]
        cfg.tools_require_approval = ["file_write"]

        mgr = StaticPermissionManager.from_config(cfg)
        assert mgr.policy.allowlist == ["read_file", "grep"]
        assert mgr.policy.denylist == ["bash"]
        assert mgr.policy.require_approval_for == ["file_write"]

    def test_from_config_comma_strings(self) -> None:
        from cc.tools.permissions import StaticPermissionManager

        cfg = MagicMock()
        cfg.tools_allowlist = "read_file, grep, glob"
        cfg.tools_denylist = "bash"
        cfg.tools_require_approval = ""

        mgr = StaticPermissionManager.from_config(cfg)
        assert mgr.policy.allowlist == ["read_file", "grep", "glob"]
        assert mgr.policy.denylist == ["bash"]
        assert mgr.policy.require_approval_for == []


class TestHitlPermissionManager:
    """Test HitlPermissionManager with mocked InterruptManager."""

    @pytest.mark.asyncio
    async def test_allow_does_not_trigger_hitl(self) -> None:
        from cc.tools.permissions import HitlPermissionManager, PermissionPolicy

        interrupt_mgr = AsyncMock()
        mgr = HitlPermissionManager(PermissionPolicy(), interrupt_mgr)
        decision = await mgr.check_permission("read_file", {"path": "a.txt"})
        assert decision == "allow"
        interrupt_mgr.request_input.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_does_not_trigger_hitl(self) -> None:
        from cc.tools.permissions import HitlPermissionManager, PermissionPolicy

        interrupt_mgr = AsyncMock()
        mgr = HitlPermissionManager(PermissionPolicy(denylist=["bash"]), interrupt_mgr)
        decision = await mgr.check_permission("bash", {})
        assert decision == "deny"
        interrupt_mgr.request_input.assert_not_called()

    @pytest.mark.asyncio
    async def test_approve_triggers_hitl_and_user_approves(self) -> None:
        from cc.hitl.contract import InterruptResponse
        from cc.tools.permissions import HitlPermissionManager, PermissionPolicy

        interrupt_mgr = AsyncMock()
        interrupt_mgr.request_input.return_value = InterruptResponse(value="yes")

        mgr = HitlPermissionManager(
            PermissionPolicy(require_approval_for=["file_write"]),
            interrupt_mgr,
        )
        decision = await mgr.check_permission("file_write", {"path": "x"})
        assert decision == "allow"
        interrupt_mgr.request_input.assert_called_once()

    @pytest.mark.asyncio
    async def test_approve_triggers_hitl_and_user_denies(self) -> None:
        from cc.hitl.contract import InterruptResponse
        from cc.tools.permissions import HitlPermissionManager, PermissionPolicy

        interrupt_mgr = AsyncMock()
        interrupt_mgr.request_input.return_value = InterruptResponse(value="no")

        mgr = HitlPermissionManager(
            PermissionPolicy(require_approval_for=["file_write"]),
            interrupt_mgr,
        )
        decision = await mgr.check_permission("file_write", {"path": "x"})
        assert decision == "deny"


class TestToolAuditLogger:
    """Test JSONL audit logging."""

    def test_log_creates_entry(self) -> None:
        from cc.tools.audit import ToolAuditLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_file = Path(tmpdir) / "audit.jsonl"
            logger = ToolAuditLogger(audit_file=audit_file)
            logger.log("bash", {"command": "ls"}, "allow", duration_ms=42.5)

            lines = audit_file.read_text().strip().split("\n")
            assert len(lines) == 1
            entry = json.loads(lines[0])
            assert entry["tool_name"] == "bash"
            assert entry["decision"] == "allow"
            assert entry["duration_ms"] == 42.5
            # Input should be hashed, not raw
            assert entry["input_hash"] != ""
            assert "ls" not in entry["input_hash"]

    def test_log_deny_shortcut(self) -> None:
        from cc.tools.audit import ToolAuditLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_file = Path(tmpdir) / "audit.jsonl"
            logger = ToolAuditLogger(audit_file=audit_file)
            logger.log_deny("bash", {"command": "rm -rf /"}, reason="policy")

            lines = audit_file.read_text().strip().split("\n")
            entry = json.loads(lines[0])
            assert entry["decision"] == "deny"
            assert entry["metadata"]["reason"] == "policy"

    def test_multiple_entries_appended(self) -> None:
        from cc.tools.audit import ToolAuditLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_file = Path(tmpdir) / "audit.jsonl"
            logger = ToolAuditLogger(audit_file=audit_file)
            logger.log_allow("read_file", {"path": "a.txt"}, duration_ms=10.0)
            logger.log_allow("grep", {"pattern": "foo"}, duration_ms=20.0)
            logger.log_deny("bash", {"command": "rm"}, reason="blocked")

            lines = audit_file.read_text().strip().split("\n")
            assert len(lines) == 3
