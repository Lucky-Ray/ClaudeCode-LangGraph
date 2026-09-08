"""Tests for guard policy evaluation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

POLICIES_DIR = Path(__file__).parent.parent.parent.parent / "cc" / "guard" / "policies"


class TestScopeRule:
    def test_scope_deny_over_allow(self) -> None:
        from cc.guard.policy import ScopeRule

        rule = ScopeRule(allow_paths=["src/**"], deny_paths=["src/auth/**"])
        ok, reason = rule.check("src/auth/secret.py")
        assert ok is False
        assert reason is not None
        assert "deny" in reason

    def test_scope_allow_list(self) -> None:
        from cc.guard.policy import ScopeRule

        rule = ScopeRule(allow_paths=["src/**"], deny_paths=[])
        ok, _ = rule.check("src/main.py")
        assert ok is True
        ok2, reason2 = rule.check("docs/readme.md")
        assert ok2 is False
        assert reason2 is not None


class TestToolGuardRule:
    def test_tool_guard_deny_pattern(self) -> None:
        from cc.guard.policy import ToolGuardRule

        rule = ToolGuardRule(deny_patterns=["rm -rf"])
        decision, reason = rule.check({"command": "rm -rf /"})
        assert decision == "deny"
        assert reason is not None

    def test_tool_guard_approve_condition(self) -> None:
        from cc.guard.policy import ToolGuardRule

        rule = ToolGuardRule(require_approval_if={"path_pattern": ["**/config/**"]})
        decision, reason = rule.check({"path": "src/utils/config/app.yml"})
        assert decision == "approve"
        assert reason is not None


class TestGuardPolicy:
    def test_evaluate_allow(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "default.yaml"))
        result = policy.evaluate("bash", {"command": "ls -la"})
        assert result.decision == "allow"

    def test_evaluate_deny(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "batch_refactor.yaml"))
        result = policy.evaluate("bash", {"command": "rm -rf /"})
        assert result.decision == "deny"
        assert result.denied

    def test_evaluate_approve_config_path(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "batch_refactor.yaml"))
        result = policy.evaluate("file_write", {"path": "src/utils/config/app.yml"})
        assert result.decision == "approve"
        assert result.needs_approval

    def test_from_yaml_default(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "default.yaml"))
        assert policy.name == "default"
        assert "bash" in policy.tool_guards

    def test_from_yaml_batch_refactor(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "batch_refactor.yaml"))
        assert policy.name == "batch_refactor"
        assert policy.resource_guards.max_turns == 30

    def test_security_audit_bash_deny_all(self) -> None:
        from cc.guard.policy import GuardPolicy

        policy = GuardPolicy.from_yaml(str(POLICIES_DIR / "security_audit.yaml"))
        result = policy.evaluate("bash", {"command": "npm install evil"})
        assert result.decision == "deny"
        allowed = policy.evaluate("bash", {"command": "ls -la"})
        assert allowed.decision == "allow"

    def test_pattern_match_star_wildcard(self) -> None:
        from cc.guard.policy import _pattern_match

        assert _pattern_match("*", "any command here")
        assert not _pattern_match("ls", "npm install")

    def test_pattern_match_regex_not_fnmatch(self) -> None:
        from cc.guard.policy import _pattern_match

        assert _pattern_match("git push.*--force", "git push origin main --force")
        assert not _pattern_match("git push.*--force", "git status")

    def test_resolve_policy_path_raises_when_missing(self) -> None:
        from cc.guard.policy import resolve_policy_path

        with pytest.raises(FileNotFoundError, match="not found"):
            resolve_policy_path("nonexistent_dir", "no_such_policy")


class TestCCToolNodeGuard:
    @pytest.mark.asyncio
    async def test_guard_deny_returns_error(self) -> None:
        from cc.guard.policy import GuardPolicy, ToolGuardRule
        from cc.langgraph.tool_node import CCToolNode

        policy = GuardPolicy(
            name="test",
            tool_guards={"bash": ToolGuardRule(deny_patterns=["rm -rf"])},
        )
        mock_tool = MagicMock()
        mock_tool.name = "bash"
        mock_tool.ainvoke = AsyncMock(return_value="should not run")

        node = CCToolNode(tools=[mock_tool], guard_policy=policy)
        msg = await node._execute_one({
            "id": "tc1",
            "name": "bash",
            "args": {"command": "rm -rf /"},
        })
        assert msg.status == "error"
        assert "Guard denied" in str(msg.content)
        mock_tool.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_guard_backward_compat(self) -> None:
        from cc.langgraph.tool_node import CCToolNode

        mock_tool = MagicMock()
        mock_tool.name = "Grep"
        mock_tool.ainvoke = AsyncMock(return_value="results")

        node = CCToolNode(tools=[mock_tool])
        msg = await node._execute_one({
            "id": "tc1",
            "name": "Grep",
            "args": {"pattern": "foo"},
        })
        assert msg.status == "success"
        mock_tool.ainvoke.assert_called_once()
