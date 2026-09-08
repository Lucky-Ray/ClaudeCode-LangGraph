"""Plan compiler — compile plans into guarded, audited graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from cc.audit.recorder import AuditTraceRecorder, NullAuditRecorder
from cc.compiler.plan import Plan
from cc.compiler.templates.registry import TemplateRegistry


@dataclass
class CompiledPlan:
    """Result of compiling a plan."""

    plan: Plan
    graph: Any
    guard_policy: Any | None
    recorder: AuditTraceRecorder | NullAuditRecorder | None


class PlanCompiler:
    """Compile structured plans into executable StateGraphs."""

    def __init__(self, template_registry: TemplateRegistry) -> None:
        self._templates = template_registry

    def compile(
        self,
        plan: Plan,
        guard_policy: Any | None = None,
        tools: list[Any] | None = None,
        checkpointer: Any | None = None,
        audit_enabled: bool = True,
        execution_id: str | None = None,
        recorder: AuditTraceRecorder | NullAuditRecorder | None = None,
    ) -> CompiledPlan:
        """Compile plan → template → guard → audit → compiled graph."""
        template = self._templates.get(plan.workflow)
        if template is None:
            raise ValueError(f"Unknown workflow template: {plan.workflow}")

        params = dict(plan.params)
        if tools:
            params["tools"] = tools
        if guard_policy:
            params["guard_policy"] = guard_policy

        graph_builder = template.instantiate(params, plan.resource_limits)

        resolved_recorder: AuditTraceRecorder | NullAuditRecorder | None = recorder
        if resolved_recorder is None and plan.audit and audit_enabled:
            resolved_recorder = AuditTraceRecorder(
                execution_id=execution_id or str(uuid4())[:12],
                plan_hash=plan.hash,
                compiled_graph=plan.workflow,
                guard_policy=guard_policy.name if guard_policy else plan.guard,
            )
        elif not plan.audit or not audit_enabled:
            resolved_recorder = NullAuditRecorder()

        if checkpointer is None:
            from langgraph.checkpoint.memory import MemorySaver
            checkpointer = MemorySaver()

        compiled = graph_builder.compile(checkpointer=checkpointer)
        return CompiledPlan(
            plan=plan,
            graph=compiled,
            guard_policy=guard_policy,
            recorder=resolved_recorder,
        )
