"""Graph template registry."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from cc.compiler.plan import PlanResourceLimits


@runtime_checkable
class GraphTemplate(Protocol):
    """Protocol for workflow graph templates."""

    name: str
    description: str

    def instantiate(self, params: dict[str, Any], limits: PlanResourceLimits) -> Any:
        """Build an uncompiled StateGraph from params and limits."""
        ...


class TemplateRegistry:
    """Registry of named graph templates."""

    def __init__(self) -> None:
        self._templates: dict[str, GraphTemplate] = {}

    def register(self, template: GraphTemplate) -> None:
        """Register a template by name."""
        self._templates[template.name] = template

    def get(self, name: str) -> GraphTemplate | None:
        """Get template by name."""
        return self._templates.get(name)

    def list_templates(self) -> list[dict[str, str]]:
        """List registered templates."""
        return [{"name": t.name, "description": t.description} for t in self._templates.values()]


def build_default_registry() -> TemplateRegistry:
    """Build registry with all built-in templates."""
    from cc.compiler.templates.batch_refactor import BatchRefactorTemplate
    from cc.compiler.templates.default import DefaultTemplate
    from cc.compiler.templates.security_audit import SecurityAuditTemplate

    registry = TemplateRegistry()
    registry.register(DefaultTemplate())
    registry.register(BatchRefactorTemplate())
    registry.register(SecurityAuditTemplate())
    return registry
