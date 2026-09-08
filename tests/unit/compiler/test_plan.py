"""Tests for Plan schema."""

from __future__ import annotations

from pathlib import Path

PLANS_DIR = Path(__file__).parent.parent.parent.parent / "plans"


class TestPlan:
    def test_from_yaml_batch_refactor(self) -> None:
        from cc.compiler.plan import Plan

        plan = Plan.from_yaml(str(PLANS_DIR / "batch_refactor_example.yaml"))
        assert plan.workflow == "batch_refactor"
        assert plan.params["find_pattern"] == "old_api_call"
        assert plan.params["replacement"] == "new_api_call"
        assert plan.guard == "batch_refactor"
        assert plan.audit is True

    def test_from_yaml_security_audit(self) -> None:
        from cc.compiler.plan import Plan

        plan = Plan.from_yaml(str(PLANS_DIR / "security_audit_example.yaml"))
        assert plan.workflow == "security_audit"
        assert len(plan.params["scan_patterns"]) >= 3
        assert plan.guard == "security_audit"

    def test_hash_includes_guard_and_audit(self) -> None:
        from cc.compiler.plan import Plan

        base = Plan(workflow="test", params={"a": 1}, guard="", audit=True)
        guarded = Plan(workflow="test", params={"a": 1}, guard="batch_refactor", audit=True)
        assert base.hash != guarded.hash

    def test_resource_limits_ignores_unknown_keys(self) -> None:
        from cc.compiler.plan import Plan
        import tempfile
        import yaml

        data = {
            "workflow": "security_audit",
            "resource_limits": {"max_tokens": 100, "unknown_key": 999},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.dump(data, f)
            path = f.name
        plan = Plan.from_yaml(path)
        assert plan.resource_limits.max_tokens == 100

    def test_hash_deterministic(self) -> None:
        from cc.compiler.plan import Plan

        plan = Plan(workflow="test", params={"a": 1})
        assert plan.hash == Plan(workflow="test", params={"a": 1}).hash
        assert len(plan.hash) == 16
