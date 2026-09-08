"""Tests for graph templates."""

from __future__ import annotations


class TestTemplateRegistry:
    def test_get_batch_refactor(self) -> None:
        from cc.compiler.templates.batch_refactor import BatchRefactorTemplate
        from cc.compiler.templates.registry import build_default_registry

        registry = build_default_registry()
        template = registry.get("batch_refactor")
        assert template is not None
        assert isinstance(template, BatchRefactorTemplate)

    def test_get_security_audit(self) -> None:
        from cc.compiler.templates.security_audit import SecurityAuditTemplate
        from cc.compiler.templates.registry import build_default_registry

        registry = build_default_registry()
        template = registry.get("security_audit")
        assert template is not None
        assert isinstance(template, SecurityAuditTemplate)

    def test_list_templates(self) -> None:
        from cc.compiler.templates.registry import build_default_registry

        registry = build_default_registry()
        names = {t["name"] for t in registry.list_templates()}
        assert "default" in names
        assert "batch_refactor" in names
        assert "security_audit" in names

    def test_batch_refactor_instantiate(self) -> None:
        from cc.compiler.plan import PlanResourceLimits
        from cc.compiler.templates.batch_refactor import BatchRefactorTemplate

        template = BatchRefactorTemplate()
        graph = template.instantiate({"find_pattern": "foo"}, PlanResourceLimits())
        assert graph is not None
        assert hasattr(graph, "compile")
