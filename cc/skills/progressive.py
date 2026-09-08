"""Progressive skill disclosure — metadata-only until activated.

Inspired by NS (noos) _NoosSkillDisclosureTool pattern. Instead of injecting
all skill contents into the system prompt, skills remain lightweight metadata.
The LLM can activate a specific skill via the `activate_skill` tool to get
the full instructions on demand. This reduces system prompt token consumption.

Usage:
    from cc.skills.progressive import SkillRegistry, build_skills_summary

    registry = SkillRegistry.from_loader(cwd)
    summary = build_skills_summary(registry)  # Short text for system prompt
    # LLM calls activate_skill("my-skill") → gets full content
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cc.skills.loader import discover_skill_files

logger = logging.getLogger(__name__)


@dataclass
class SkillMeta:
    """Lightweight skill metadata — loaded eagerly, content loaded lazily."""

    name: str
    description: str
    trigger: str
    source_path: Path
    _activated: bool = field(default=False, repr=False)
    _content: str | None = field(default=None, repr=False)

    def activate(self) -> str:
        """Load and return the full skill content (lazy, cached)."""
        if not self._activated:
            try:
                raw = self.source_path.read_text(encoding="utf-8")
                # Strip frontmatter if present
                import re
                fm_match = re.match(r"^---\s*\n.*?\n---\s*\n(.*)$", raw, re.DOTALL)
                self._content = fm_match.group(1).strip() if fm_match else raw.strip()
            except (OSError, UnicodeDecodeError) as e:
                logger.warning("Failed to load skill %s: %s", self.name, e)
                self._content = f"Error loading skill '{self.name}': {e}"
            self._activated = True
        return self._content or ""

    @property
    def is_activated(self) -> bool:
        return self._activated


class SkillRegistry:
    """Registry of available skills with progressive disclosure."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillMeta] = {}

    def register(self, meta: SkillMeta) -> None:
        self._skills[meta.name.lower()] = meta

    def get(self, name: str) -> SkillMeta | None:
        return self._skills.get(name.lower())

    def list_all(self) -> list[SkillMeta]:
        return list(self._skills.values())

    def list_activated(self) -> list[SkillMeta]:
        return [s for s in self._skills.values() if s.is_activated]

    @classmethod
    def from_loader(cls, cwd: str, claude_dir: Path | None = None) -> SkillRegistry:
        """Build registry by scanning skill directories.

        Searches: ~/.claude/skills/ and .claude/skills/ in project.
        """
        registry = cls()
        base_dir = claude_dir or (Path.home() / ".claude")
        search_dirs = [
            base_dir / "skills",
            Path(cwd) / ".claude" / "skills",
        ]
        for skills_dir in search_dirs:
            if not skills_dir.is_dir():
                continue
            for skill_file in discover_skill_files(skills_dir):
                meta = _parse_skill_meta(skill_file)
                if meta:
                    registry.register(meta)
        return registry


def _parse_skill_meta(path: Path) -> SkillMeta | None:
    """Parse only the frontmatter of a skill file (no body content loaded)."""
    import re

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    name = path.parent.name if path.name == "SKILL.md" else path.stem
    description = ""
    trigger = ""

    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if fm_match:
        for line in fm_match.group(1).splitlines():
            if line.startswith("name:"):
                name = line.split(":", 1)[1].strip().strip("\"'")
            elif line.startswith("description:"):
                description = line.split(":", 1)[1].strip().strip("\"'")
            elif line.startswith("trigger:"):
                trigger = line.split(":", 1)[1].strip().strip("\"'")

    if not text.strip():
        return None

    return SkillMeta(
        name=name,
        description=description or f"Skill: {name}",
        trigger=trigger,
        source_path=path,
    )


def build_skills_summary(registry: SkillRegistry) -> str | None:
    """Build a short skills summary for the system prompt.

    Lists skill names and descriptions without full content.
    Returns None if no skills are available.
    """
    skills = registry.list_all()
    if not skills:
        return None

    lines = [
        "# Available Skills",
        "",
        "The following skills are available. Use the `activate_skill` tool "
        "with the skill name to get detailed instructions when needed.",
        "",
    ]
    for s in skills:
        desc = f" — {s.description}" if s.description else ""
        trigger = f" (trigger: {s.trigger})" if s.trigger else ""
        lines.append(f"- **{s.name}**{desc}{trigger}")

    return "\n".join(lines)


def build_activate_skill_schema() -> dict[str, Any]:
    """Return a tool schema for the activate_skill tool.

    This can be registered as a tool alongside other CC tools.
    """
    return {
        "name": "activate_skill",
        "description": (
            "Activate a skill by name to get its detailed instructions. "
            "Use this when you need specialized guidance for a task that "
            "matches one of the available skills."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "The name of the skill to activate.",
                }
            },
            "required": ["skill_name"],
        },
    }
