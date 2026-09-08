"""Tests for dynamic agent-card assembly (Batch 13)."""

from __future__ import annotations

from pathlib import Path

from cc.server.agent_card import build_agent_card, gather_skill_names, gather_tool_names


class _Cfg:
    model = "claude-x"


class TestBuildAgentCard:
    def test_includes_tools_and_skills(self) -> None:
        card = build_agent_card(_Cfg(), tool_names=["Grep", "Bash"], skill_names=["commit"])
        assert card["tools"] == ["Bash", "Grep"]  # sorted
        assert card["skills"] == ["commit"]
        assert card["capabilities"]["progressive_skills"] is True
        assert card["default_model"] == "claude-x"
        assert card["endpoints"]["health"] == "/health"

    def test_empty_defaults(self) -> None:
        card = build_agent_card(_Cfg())
        assert card["tools"] == []
        assert card["skills"] == []
        assert card["capabilities"]["progressive_skills"] is False


class TestGatherToolNames:
    def test_name_attribute(self) -> None:
        class T:
            def __init__(self, n: str) -> None:
                self.name = n

        assert gather_tool_names([T("a"), T("b")]) == ["a", "b"]

    def test_get_name_method(self) -> None:
        class T:
            def get_name(self) -> str:
                return "x"

        assert gather_tool_names([T()]) == ["x"]

    def test_handles_none(self) -> None:
        assert gather_tool_names(None) == []


class TestGatherSkillNames:
    def test_finds_skill(self, tmp_path: Path) -> None:
        d = tmp_path / ".claude" / "skills"
        d.mkdir(parents=True)
        (d / "commit.md").write_text("---\nname: commit\n---\nbody", encoding="utf-8")
        names = gather_skill_names(str(tmp_path))
        assert "commit" in names
