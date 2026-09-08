"""Tests for progressive skill disclosure (Batch 12).

Covers SkillRegistry scanning, lazy activation, build_skills_summary, and the
ActivateSkillTool wrapper.
"""

from __future__ import annotations

from pathlib import Path

from cc.skills.activate_tool import ActivateSkillTool
from cc.skills.progressive import (
    SkillRegistry,
    build_activate_skill_schema,
    build_skills_summary,
)


def _make_skill(dir_: Path, name: str, desc: str, body: str) -> None:
    (dir_ / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: {desc}\n---\n{body}",
        encoding="utf-8",
    )


class TestSkillRegistry:
    def test_scan_and_lazy_activate(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".claude" / "skills"
        skills_dir.mkdir(parents=True)
        _make_skill(skills_dir, "commit", "Create a git commit", "Full commit instructions.")

        registry = SkillRegistry.from_loader(str(tmp_path), claude_dir=tmp_path / "nohome")
        metas = registry.list_all()
        assert len(metas) == 1
        meta = metas[0]
        assert meta.name == "commit"
        # Body not loaded until activate()
        assert not meta.is_activated
        content = meta.activate()
        assert "Full commit instructions." in content
        assert meta.is_activated

    def test_get_case_insensitive(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".claude" / "skills"
        skills_dir.mkdir(parents=True)
        _make_skill(skills_dir, "review", "Review code", "Review body.")
        registry = SkillRegistry.from_loader(str(tmp_path), claude_dir=tmp_path / "nohome")
        assert registry.get("REVIEW") is not None
        assert registry.get("missing") is None


class TestBuildSkillsSummary:
    def test_summary_lists_names(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".claude" / "skills"
        skills_dir.mkdir(parents=True)
        _make_skill(skills_dir, "commit", "Create a git commit", "body")
        registry = SkillRegistry.from_loader(str(tmp_path), claude_dir=tmp_path / "nohome")
        summary = build_skills_summary(registry)
        assert summary is not None
        assert "commit" in summary
        assert "activate_skill" in summary

    def test_empty_registry_returns_none(self) -> None:
        assert build_skills_summary(SkillRegistry()) is None


class TestActivateSkillTool:
    def _registry(self, tmp_path: Path) -> SkillRegistry:
        skills_dir = tmp_path / ".claude" / "skills"
        skills_dir.mkdir(parents=True)
        _make_skill(skills_dir, "commit", "Create a git commit", "ACTIVATED BODY")
        return SkillRegistry.from_loader(str(tmp_path), claude_dir=tmp_path / "nohome")

    async def test_schema(self, tmp_path: Path) -> None:
        tool = ActivateSkillTool(self._registry(tmp_path))
        assert tool.get_name() == "activate_skill"
        schema = tool.get_schema()
        assert "skill_name" in schema.input_schema["properties"]

    async def test_activate_returns_body(self, tmp_path: Path) -> None:
        tool = ActivateSkillTool(self._registry(tmp_path))
        result = await tool.execute({"skill_name": "commit"})
        assert not result.is_error
        assert "ACTIVATED BODY" in result.text

    async def test_unknown_skill_is_error(self, tmp_path: Path) -> None:
        tool = ActivateSkillTool(self._registry(tmp_path))
        result = await tool.execute({"skill_name": "nope"})
        assert result.is_error
        assert "not found" in result.text

    async def test_missing_name_is_error(self, tmp_path: Path) -> None:
        tool = ActivateSkillTool(self._registry(tmp_path))
        result = await tool.execute({})
        assert result.is_error


def test_activate_skill_schema_shape() -> None:
    schema = build_activate_skill_schema()
    assert schema["name"] == "activate_skill"
    assert schema["input_schema"]["required"] == ["skill_name"]
