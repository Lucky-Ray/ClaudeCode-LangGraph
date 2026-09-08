"""Tests for PlanCompiler."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

PLANS_DIR = Path(__file__).parent.parent.parent.parent / "plans"


class TestPlanCompiler:
    def test_compile_batch_refactor(self) -> None:
        from cc.compiler.compiler import PlanCompiler
        from cc.compiler.plan import Plan
        from cc.compiler.templates.registry import build_default_registry
        from cc.guard.policy import GuardPolicy

        plan = Plan.from_yaml(str(PLANS_DIR / "batch_refactor_example.yaml"))
        policies_dir = Path(__file__).parent.parent.parent.parent / "cc" / "guard" / "policies"
        guard = GuardPolicy.from_yaml(str(policies_dir / "batch_refactor.yaml"))

        registry = build_default_registry()
        compiler = PlanCompiler(registry)
        from langgraph.checkpoint.memory import MemorySaver
        compiled = compiler.compile(plan, guard_policy=guard, checkpointer=MemorySaver())

        assert compiled.plan.workflow == "batch_refactor"
        assert compiled.guard_policy is not None
        assert compiled.recorder is not None
        assert compiled.graph is not None
        assert hasattr(compiled.graph, "ainvoke")

    @pytest.mark.asyncio
    async def test_compile_security_audit_invoke(self) -> None:
        from cc.compiler.compiler import PlanCompiler
        from cc.compiler.plan import Plan
        from cc.compiler.templates.registry import build_default_registry

        plan = Plan.from_yaml(str(PLANS_DIR / "security_audit_example.yaml"))
        registry = build_default_registry()
        compiler = PlanCompiler(registry)
        from langgraph.checkpoint.memory import MemorySaver
        compiled = compiler.compile(plan, checkpointer=MemorySaver())

        result = await compiled.graph.ainvoke(
            {**plan.params},
            config={"configurable": {**plan.params, "thread_id": "test-thread"}},
        )
        assert "report" in result
        assert "Security Audit Report" in result["report"]

    def test_unknown_template_raises(self) -> None:
        from cc.compiler.compiler import PlanCompiler
        from cc.compiler.plan import Plan
        from cc.compiler.templates.registry import TemplateRegistry

        compiler = PlanCompiler(TemplateRegistry())
        plan = Plan(workflow="nonexistent")
        with pytest.raises(ValueError, match="Unknown workflow"):
            compiler.compile(plan)
