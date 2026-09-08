"""Tests for cc.utils.package_split — validate split structure."""

from __future__ import annotations

from cc.utils.package_split import PACKAGE_MAP, generate_pyproject_toml, validate_split


class TestPackageSplit:
    def test_no_circular_dependencies(self) -> None:
        issues = validate_split()
        circular = [i for i in issues if "Circular" in i]
        assert circular == [], f"Circular deps found: {circular}"

    def test_all_packages_defined(self) -> None:
        assert "cc-core" in PACKAGE_MAP
        assert "cc-langgraph" in PACKAGE_MAP
        assert "cc-server" in PACKAGE_MAP
        assert "cc-cli" in PACKAGE_MAP

    def test_core_has_no_internal_deps(self) -> None:
        core = PACKAGE_MAP["cc-core"]
        internal_deps = [d for d in core.dependencies if d in PACKAGE_MAP]
        assert internal_deps == [], "cc-core should not depend on other cc packages"

    def test_langgraph_depends_on_core(self) -> None:
        lg = PACKAGE_MAP["cc-langgraph"]
        assert "cc-core" in lg.dependencies

    def test_server_depends_on_core(self) -> None:
        srv = PACKAGE_MAP["cc-server"]
        assert "cc-core" in srv.dependencies

    def test_cli_depends_on_core(self) -> None:
        cli = PACKAGE_MAP["cc-cli"]
        assert "cc-core" in cli.dependencies

    def test_generate_pyproject_toml_core(self) -> None:
        toml = generate_pyproject_toml("cc-core")
        assert 'name = "cc-core"' in toml
        assert "anthropic" in toml
        assert "hatchling" in toml

    def test_generate_pyproject_toml_unknown_raises(self) -> None:
        import pytest
        with pytest.raises(ValueError, match="Unknown package"):
            generate_pyproject_toml("nonexistent")
