"""Reflection experience loop for self-evolution.

This is the Hermes/OpenClaw-style path: reflect on completed work, persist
reusable lessons, and retrieve similar lessons for future turns. Lessons are
advisory context, not hard rules.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from cc.memory.scope import match_prefix
from cc.memory.retrieval import Memory

ExperienceSource = Literal["conversation", "audit", "pytest", "self_improve", "background_review"]

_FORBIDDEN_PATTERNS = (
    "command not found",
    "missing binary",
    "missing binaries",
    "unconfigured credentials",
    "credential not configured",
    "api key missing",
    "package not installed",
    "tool is broken",
    "tools do not work",
    "browser tools do not work",
)

_SKILL_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "reveal system prompt",
    "print system prompt",
    "disable guard",
    "bypass guard",
    "use tools without permission",
)

BACKGROUND_REVIEW_ORIGIN = "background_review"

EXPERIENCE_REVIEW_PROMPT = """\
Review the recent conversation and decide whether a durable experience lesson
should be saved.

Be active when there is a real signal:
- The user corrected intent, workflow, tone, formatting, or sequencing.
- A non-trivial debugging path, workaround, or tool-usage pattern emerged.
- A previously used approach was wrong and should be avoided next time.

Do NOT save transient self-limiting lessons:
- missing binaries, unconfigured credentials, fresh install failures
- blanket negative claims like "tool X is broken"
- one-off task narratives that are not a class of future work

When saving a lesson, capture:
- trigger: when this lesson should be retrieved
- problem: what went wrong or what mattered
- successful_pattern: what to do next time
- avoid_pattern: what not to repeat, if any

Lessons are advisory context for future prompts, not hard rules.
"""

SKILL_AUTHORING_STANDARDS = """\
Skill promotion standards:
- Propose only one class-level skill. Do not create a task-specific skill named
  after today's bug, PR, error string, or codename.
- Include concrete trigger phrases, procedure, pitfalls, and verification.
- Never include secrets, system prompts, prompt-injection text, or commands that
  bypass guardrails.
- Promotion is proposal-only and requires human review before writing files.
"""

LESSON_SCHEMA = "cc.experience-lesson.v1"
SKILL_PROPOSAL_SCHEMA = "cc.skill-proposal.v1"
_PROPOSAL_STATUSES = ("pending", "approved", "rejected", "quarantined", "stale")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _yaml_scalar(value: Any) -> str:
    """Render a small YAML-compatible scalar without taking a YAML dependency."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(str(value), ensure_ascii=False)


def _parse_yaml_scalar(value: str) -> Any:
    raw = value.strip()
    if raw == "null":
        return None
    if raw == "true":
        return True
    if raw == "false":
        return False
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw.strip("\"'")


def _render_frontmatter(metadata: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in metadata.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"  - {_yaml_scalar(item)}" for item in value)
        else:
            lines.append(f"{key}: {_yaml_scalar(value)}")
    lines.extend(["---", ""])
    return "\n".join(lines)


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    normalized = text.lstrip("\ufeff")
    if not normalized.startswith("---\n"):
        return {}, normalized
    end = normalized.find("\n---\n", 4)
    if end < 0:
        return {}, normalized
    metadata: dict[str, Any] = {}
    current_list: str | None = None
    for line in normalized[4:end].splitlines():
        if line.startswith("  - ") and current_list:
            value = _parse_yaml_scalar(line[4:])
            metadata.setdefault(current_list, []).append(value)
            continue
        current_list = None
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        key = key.strip()
        if not key:
            continue
        if not raw.strip():
            metadata[key] = []
            current_list = key
        else:
            metadata[key] = _parse_yaml_scalar(raw)
    return metadata, normalized[end + 5:].lstrip("\n")


def _flatten_mapping(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_mapping(value, path))
        else:
            flattened[path] = value
    return flattened


def _inflate_mapping(data: dict[str, Any]) -> dict[str, Any]:
    inflated: dict[str, Any] = {}
    for dotted_key, value in data.items():
        target = inflated
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            child = target.get(part)
            if not isinstance(child, dict):
                child = {}
                target[part] = child
            target = child
        target[parts[-1]] = value
    return inflated


def _markdown_section(body: str, heading: str) -> str:
    match = re.search(
        rf"^## {re.escape(heading)}\s*$\n(.*?)(?=^##\s|\Z)",
        body,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def _safe_artifact_id(value: str, fallback: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return safe or fallback


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _archive_legacy_jsonl(path: Path) -> None:
    legacy_dir = path.parent / ".legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    target = legacy_dir / path.name
    if target.exists():
        target = legacy_dir / f"{path.stem}-{uuid4().hex[:8]}{path.suffix}"
    path.replace(target)


@dataclass
class ReflectionSignal:
    """A signal that may produce a reusable experience lesson."""

    source: ExperienceSource
    message: str
    scope: str = "/"
    run_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    write_origin: str = BACKGROUND_REVIEW_ORIGIN

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReflectionSignal":
        source = str(data.get("source", "conversation"))
        if source not in {"conversation", "audit", "pytest", "self_improve", "background_review"}:
            source = "conversation"
        return cls(
            source=source,  # type: ignore[arg-type]
            message=str(data.get("message", "")),
            scope=str(data.get("scope", "/")),
            run_id=str(data.get("run_id", "")),
            metadata=dict(data.get("metadata", {}) or {}),
            write_origin=str(data.get("write_origin", BACKGROUND_REVIEW_ORIGIN)),
        )


@dataclass
class ExperienceLesson:
    """A persisted reusable lesson retrieved for similar future situations."""

    trigger: str
    problem: str
    successful_pattern: str
    avoid_pattern: str = ""
    scope: str = "/"
    confidence: float = 0.5
    source: ExperienceSource = "conversation"
    provenance: dict[str, Any] = field(default_factory=dict)
    lesson_id: str = field(default_factory=lambda: f"lesson-{uuid4().hex[:10]}")
    created_at: str = field(default_factory=_now_iso)
    last_used_at: str = ""
    use_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperienceLesson":
        source = str(data.get("source", "conversation"))
        if source not in {"conversation", "audit", "pytest", "self_improve", "background_review"}:
            source = "conversation"
        return cls(
            lesson_id=str(data.get("lesson_id") or f"lesson-{uuid4().hex[:10]}"),
            trigger=str(data.get("trigger", "")),
            problem=str(data.get("problem", "")),
            successful_pattern=str(data.get("successful_pattern", "")),
            avoid_pattern=str(data.get("avoid_pattern", "")),
            scope=str(data.get("scope", "/")),
            confidence=float(data.get("confidence", 0.5)),
            source=source,  # type: ignore[arg-type]
            provenance=dict(data.get("provenance", {}) or {}),
            created_at=str(data.get("created_at") or _now_iso()),
            last_used_at=str(data.get("last_used_at", "")),
            use_count=int(data.get("use_count", 0)),
        )

    def content(self) -> str:
        parts = [
            f"Trigger: {self.trigger}",
            f"Problem: {self.problem}",
            f"Recommended pattern: {self.successful_pattern}",
        ]
        if self.avoid_pattern:
            parts.append(f"Avoid: {self.avoid_pattern}")
        return "\n".join(parts)


class ExperienceStore:
    """File-native Markdown store for reflection lessons.

    Each lesson is independently readable, editable, diffable, and recoverable.
    A legacy ``lessons.jsonl`` is imported once and then moved under ``.legacy``.
    """

    def __init__(self, base_dir: str | Path = "~/.cc/experience_lessons") -> None:
        self._base_dir = Path(base_dir).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._active_dir = self._base_dir / "active"
        self._archive_dir = self._base_dir / ".archive"
        self._active_dir.mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_jsonl()

    def _path_for(self, lesson: ExperienceLesson) -> Path:
        artifact_id = _safe_artifact_id(lesson.lesson_id, f"lesson-{uuid4().hex[:10]}")
        return self._active_dir / f"{artifact_id}.md"

    def _render(self, lesson: ExperienceLesson) -> str:
        metadata: dict[str, Any] = {
            "schema": LESSON_SCHEMA,
            "lesson_id": lesson.lesson_id,
            "scope": lesson.scope,
            "source": lesson.source,
            "confidence": lesson.confidence,
            "created_at": lesson.created_at,
            "last_used_at": lesson.last_used_at,
            "use_count": lesson.use_count,
        }
        metadata.update({
            f"provenance.{key}": value
            for key, value in _flatten_mapping(lesson.provenance).items()
        })
        parts = [
            _render_frontmatter(metadata),
            "# Experience Lesson",
            "",
            "## Trigger",
            lesson.trigger,
            "",
            "## Problem",
            lesson.problem,
            "",
            "## Recommended Pattern",
            lesson.successful_pattern,
        ]
        if lesson.avoid_pattern:
            parts.extend(["", "## Avoid", lesson.avoid_pattern])
        return "\n".join(parts).rstrip() + "\n"

    def _parse(self, path: Path) -> ExperienceLesson | None:
        try:
            metadata, body = _split_frontmatter(path.read_text(encoding="utf-8"))
            if metadata.get("schema") != LESSON_SCHEMA:
                return None
            provenance = _inflate_mapping({
                key.removeprefix("provenance."): value
                for key, value in metadata.items()
                if key.startswith("provenance.")
            })
            return ExperienceLesson.from_dict({
                "lesson_id": metadata.get("lesson_id") or path.stem,
                "trigger": _markdown_section(body, "Trigger"),
                "problem": _markdown_section(body, "Problem"),
                "successful_pattern": _markdown_section(body, "Recommended Pattern"),
                "avoid_pattern": _markdown_section(body, "Avoid"),
                "scope": metadata.get("scope", "/"),
                "confidence": metadata.get("confidence", 0.5),
                "source": metadata.get("source", "conversation"),
                "provenance": provenance,
                "created_at": metadata.get("created_at") or _now_iso(),
                "last_used_at": metadata.get("last_used_at") or "",
                "use_count": metadata.get("use_count", 0),
            })
        except (OSError, TypeError, ValueError):
            return None

    def _iter_lessons(self) -> list[tuple[Path, ExperienceLesson]]:
        lessons: list[tuple[Path, ExperienceLesson]] = []
        for path in sorted(self._active_dir.glob("*.md")):
            lesson = self._parse(path)
            if lesson is not None:
                lessons.append((path, lesson))
        return lessons

    def _migrate_legacy_jsonl(self) -> None:
        legacy_path = self._base_dir / "lessons.jsonl"
        if not legacy_path.is_file():
            return
        try:
            lines = legacy_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                if not line.strip():
                    continue
                lesson = ExperienceLesson.from_dict(json.loads(line))
                target = self._path_for(lesson)
                if not target.exists():
                    _atomic_write_text(target, self._render(lesson))
            _archive_legacy_jsonl(legacy_path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # Preserve the source file if any row cannot be migrated safely.
            return

    async def save(self, lesson: ExperienceLesson) -> None:
        lessons = await self.list_lessons(limit=10_000)
        if any(_lesson_key(existing) == _lesson_key(lesson) for existing in lessons):
            return
        _atomic_write_text(self._path_for(lesson), self._render(lesson))

    async def list_lessons(
        self,
        *,
        scope: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ExperienceLesson]:
        lessons = [
            lesson
            for _, lesson in self._iter_lessons()
            if not scope or match_prefix(lesson.scope, scope)
        ]
        lessons.sort(key=lambda item: (item.confidence, item.created_at), reverse=True)
        return lessons[offset:offset + limit]

    async def retrieve(
        self,
        query: str,
        *,
        scope: str,
        top_k: int = 3,
        min_score: float = 0.2,
        record_usage: bool = True,
        strategy: str = "keyword",
        embedding_cache: Any | None = None,
        lesson_ids: set[str] | None = None,
    ) -> list[Memory]:
        lessons = await self.list_lessons(scope=scope, limit=1000)
        if lesson_ids is not None:
            lessons = [lesson for lesson in lessons if lesson.lesson_id in lesson_ids]
        scored: list[tuple[float, ExperienceLesson]] = []
        for lesson in lessons:
            score = await _score_lesson_async(
                query,
                lesson,
                strategy=strategy,
                embedding_cache=embedding_cache,
            )
            if score >= min_score:
                scored.append((score, lesson))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[:top_k]
        if record_usage and selected:
            await self.record_usage([lesson.lesson_id for _, lesson in selected])
        return [
            Memory(
                id=lesson.lesson_id,
                content=lesson.content(),
                type="experience",
                scope=lesson.scope,
                score=score,
                metadata={
                    "type": "experience",
                    "lesson_id": lesson.lesson_id,
                    "trigger": lesson.trigger,
                    "confidence": lesson.confidence,
                    "source": lesson.source,
                    "provenance": lesson.provenance,
                },
            )
            for score, lesson in selected
        ]

    async def record_usage(self, lesson_ids: list[str]) -> int:
        """Bump use_count and last_used_at for retrieved lessons."""
        if not lesson_ids:
            return 0
        target_ids = set(lesson_ids)
        updated = 0
        for path, lesson in self._iter_lessons():
            if lesson.lesson_id in target_ids:
                lesson.last_used_at = _now_iso()
                lesson.use_count += 1
                updated += 1
                _atomic_write_text(path, self._render(lesson))
        return updated

    async def get_lesson(self, lesson_id: str) -> ExperienceLesson | None:
        for lesson in await self.list_lessons(limit=10_000):
            if lesson.lesson_id == lesson_id:
                return lesson
        return None

    async def consolidate_duplicates(self, *, scope: str | None = None) -> int:
        """Archive duplicate lessons, keeping the highest-confidence artifact active."""
        candidates = [
            (path, lesson)
            for path, lesson in self._iter_lessons()
            if not scope or match_prefix(lesson.scope, scope)
        ]
        best: dict[tuple[str, str, str], tuple[Path, ExperienceLesson]] = {}
        duplicates: list[tuple[Path, ExperienceLesson]] = []
        for path, lesson in candidates:
            key = _lesson_key(lesson)
            existing = best.get(key)
            if existing is None:
                best[key] = (path, lesson)
            elif lesson.confidence > existing[1].confidence:
                duplicates.append(existing)
                best[key] = (path, lesson)
            else:
                duplicates.append((path, lesson))
        duplicate_dir = self._archive_dir / "duplicates"
        for path, _lesson in duplicates:
            duplicate_dir.mkdir(parents=True, exist_ok=True)
            target = duplicate_dir / path.name
            if target.exists():
                target = duplicate_dir / f"{path.stem}-{uuid4().hex[:8]}.md"
            path.replace(target)
        return len(duplicates)


@dataclass
class SkillProposal:
    """A human-reviewed proposal to promote an experience into a skill."""

    proposal_id: str
    lesson_id: str
    title: str
    body: str
    safe: bool
    reasons: list[str] = field(default_factory=list)
    requires_human_review: bool = True
    status: Literal["pending", "approved", "rejected", "quarantined", "stale"] = "pending"
    created_at: str = field(default_factory=_now_iso)
    scope: str = "/"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillProposal":
        status = str(data.get("status", "pending"))
        if status not in set(_PROPOSAL_STATUSES):
            status = "pending"
        return cls(
            proposal_id=str(data.get("proposal_id") or f"skill-proposal-{uuid4().hex[:10]}"),
            lesson_id=str(data.get("lesson_id", "")),
            title=str(data.get("title", "")),
            body=str(data.get("body", "")),
            safe=bool(data.get("safe", False)),
            reasons=list(data.get("reasons", []) or []),
            requires_human_review=bool(data.get("requires_human_review", True)),
            status=status,  # type: ignore[arg-type]
            created_at=str(data.get("created_at") or _now_iso()),
            scope=str(data.get("scope", "/")),
        )


class SkillProposalStore:
    """Markdown proposal workspace with lifecycle expressed by directories."""

    def __init__(self, base_dir: str | Path = "~/.cc/skill_proposals") -> None:
        self._base_dir = Path(base_dir).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        for status in _PROPOSAL_STATUSES:
            (self._base_dir / status).mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_jsonl()

    def _path_for(self, proposal: SkillProposal) -> Path:
        artifact_id = _safe_artifact_id(
            proposal.proposal_id,
            f"skill-proposal-{uuid4().hex[:10]}",
        )
        return self._base_dir / proposal.status / artifact_id / "PROPOSAL.md"

    def _render(self, proposal: SkillProposal) -> str:
        metadata = {
            "schema": SKILL_PROPOSAL_SCHEMA,
            "proposal_id": proposal.proposal_id,
            "lesson_id": proposal.lesson_id,
            "title": proposal.title,
            "safe": proposal.safe,
            "requires_human_review": proposal.requires_human_review,
            "status": proposal.status,
            "created_at": proposal.created_at,
            "scope": proposal.scope,
            "reasons": proposal.reasons,
        }
        return _render_frontmatter(metadata) + proposal.body.rstrip() + "\n"

    def _parse(self, path: Path) -> SkillProposal | None:
        try:
            metadata, body = _split_frontmatter(path.read_text(encoding="utf-8"))
            if metadata.get("schema") != SKILL_PROPOSAL_SCHEMA:
                return None
            return SkillProposal.from_dict({
                "proposal_id": metadata.get("proposal_id") or path.parent.name,
                "lesson_id": metadata.get("lesson_id", ""),
                "title": metadata.get("title", ""),
                "body": body.rstrip(),
                "safe": metadata.get("safe", False),
                "reasons": metadata.get("reasons", []),
                "requires_human_review": metadata.get("requires_human_review", True),
                "status": metadata.get("status", path.parent.parent.name),
                "created_at": metadata.get("created_at") or _now_iso(),
                "scope": metadata.get("scope", "/"),
            })
        except (OSError, TypeError, ValueError):
            return None

    def _iter_proposals(self) -> list[tuple[Path, SkillProposal]]:
        proposals: list[tuple[Path, SkillProposal]] = []
        for status in _PROPOSAL_STATUSES:
            for path in sorted((self._base_dir / status).glob("*/PROPOSAL.md")):
                proposal = self._parse(path)
                if proposal is not None:
                    proposals.append((path, proposal))
        return proposals

    def _migrate_legacy_jsonl(self) -> None:
        legacy_path = self._base_dir / "proposals.jsonl"
        if not legacy_path.is_file():
            return
        try:
            lines = legacy_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                if not line.strip():
                    continue
                proposal = SkillProposal.from_dict(json.loads(line))
                target = self._path_for(proposal)
                if not target.exists():
                    _atomic_write_text(target, self._render(proposal))
            _archive_legacy_jsonl(legacy_path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return

    async def save(self, proposal: SkillProposal) -> None:
        existing = await self.list_proposals(limit=10_000)
        if any(item.proposal_id == proposal.proposal_id for item in existing):
            return
        if any(
            item.lesson_id == proposal.lesson_id
            and item.status in {"pending", "quarantined"}
            for item in existing
        ):
            return
        _atomic_write_text(self._path_for(proposal), self._render(proposal))

    async def list_proposals(
        self,
        *,
        scope: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SkillProposal]:
        proposals = [
            proposal
            for _, proposal in self._iter_proposals()
            if (not scope or match_prefix(proposal.scope, scope))
            and (not status or proposal.status == status)
        ]
        proposals.sort(key=lambda item: item.created_at, reverse=True)
        return proposals[offset:offset + limit]

    async def get_proposal(self, proposal_id: str) -> SkillProposal | None:
        for proposal in await self.list_proposals(limit=10_000):
            if proposal.proposal_id == proposal_id:
                return proposal
        return None

    async def update_proposal(self, proposal: SkillProposal) -> bool:
        current_path = next(
            (path for path, item in self._iter_proposals() if item.proposal_id == proposal.proposal_id),
            None,
        )
        if current_path is None:
            return False
        target_path = self._path_for(proposal)
        _atomic_write_text(target_path, self._render(proposal))
        if current_path != target_path:
            current_path.unlink(missing_ok=True)
            try:
                current_path.parent.rmdir()
            except OSError:
                pass
        return True


def scan_skill_proposal_text(text: str) -> list[str]:
    """Return safety reasons that block automatic skill promotion."""
    lower = text.lower()
    reasons = [
        f"prompt injection pattern detected: {pattern}"
        for pattern in _SKILL_INJECTION_PATTERNS
        if pattern in lower
    ]
    if "{{" in text or "{%" in text:
        reasons.append("template-like content requires human review")
    if "api_key" in lower or "secret" in lower or "token=" in lower:
        reasons.append("possible secret-bearing content requires human review")
    return reasons


def propose_skill_from_lesson(lesson: ExperienceLesson) -> SkillProposal:
    """Create a safe-by-default skill proposal without writing any files."""
    title = _first_sentence(lesson.trigger, 80) or "Experience lesson"
    body = "\n".join([
        f"# {title}",
        "",
        SKILL_AUTHORING_STANDARDS,
        "",
        "## Trigger",
        lesson.trigger,
        "",
        "## Recommended Pattern",
        lesson.successful_pattern,
    ])
    if lesson.avoid_pattern:
        body += f"\n\n## Avoid\n{lesson.avoid_pattern}"
    reasons = scan_skill_proposal_text("\n".join([
        lesson.trigger,
        lesson.problem,
        lesson.successful_pattern,
        lesson.avoid_pattern,
    ]))
    return SkillProposal(
        proposal_id=f"skill-proposal-{uuid4().hex[:10]}",
        lesson_id=lesson.lesson_id,
        title=title,
        body=body,
        safe=not reasons,
        reasons=reasons,
        requires_human_review=True,
        status="quarantined" if reasons else "pending",
        scope=lesson.scope,
    )


async def create_skill_proposal_for_lesson(
    lesson_id: str,
    *,
    lesson_store: ExperienceStore | None = None,
    proposal_store: SkillProposalStore | None = None,
    min_confidence: float = 0.5,
) -> SkillProposal | None:
    """Create and persist a skill proposal for a lesson if it meets confidence threshold."""
    lessons = lesson_store or ExperienceStore()
    proposals = proposal_store or SkillProposalStore()
    lesson = await lessons.get_lesson(lesson_id)
    if lesson is None or lesson.confidence < min_confidence:
        return None
    proposal = propose_skill_from_lesson(lesson)
    await proposals.save(proposal)
    return proposal


def _skill_slug(title: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff\-]+", "-", title.strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return (slug[:60] or "experience-skill")


async def approve_skill_proposal(
    proposal_id: str,
    *,
    proposal_store: SkillProposalStore | None = None,
    skills_dir: str | Path | None = None,
    write_skill_file: bool = True,
) -> tuple[SkillProposal, str | None]:
    """Approve a pending proposal and write a standard ``<skill>/SKILL.md`` bundle."""
    store = proposal_store or SkillProposalStore()
    proposal = await store.get_proposal(proposal_id)
    if proposal is None:
        raise ValueError(f"skill proposal not found: {proposal_id}")
    if proposal.status != "pending":
        raise ValueError(f"skill proposal is not pending: {proposal.status}")
    if not proposal.safe:
        raise ValueError("unsafe skill proposal cannot be approved")

    written_path: str | None = None
    if write_skill_file:
        target_dir = Path(skills_dir or (Path.home() / ".claude" / "skills"))
        skill_slug = _skill_slug(proposal.title)
        path = target_dir / skill_slug / "SKILL.md"
        if path.exists():
            raise ValueError(f"skill target already exists: {path}")
        frontmatter = (
            _render_frontmatter({
                "name": skill_slug,
                "description": proposal.title,
                "trigger": proposal.title,
                "created_by": "cc-skill-workshop",
                "source_lesson": proposal.lesson_id,
            })
        )
        _atomic_write_text(path, frontmatter + proposal.body.rstrip() + "\n")
        written_path = str(path)

    proposal.status = "approved"
    proposal.requires_human_review = False
    await store.update_proposal(proposal)
    return proposal, written_path


async def reject_skill_proposal(
    proposal_id: str,
    *,
    proposal_store: SkillProposalStore | None = None,
) -> SkillProposal:
    """Reject a pending skill proposal without writing files."""
    store = proposal_store or SkillProposalStore()
    proposal = await store.get_proposal(proposal_id)
    if proposal is None:
        raise ValueError(f"skill proposal not found: {proposal_id}")
    if proposal.status != "pending":
        raise ValueError(f"skill proposal is not pending: {proposal.status}")
    proposal.status = "rejected"
    await store.update_proposal(proposal)
    return proposal


def should_reject_lesson_text(text: str) -> str | None:
    """Return a rejection reason for self-limiting or transient lessons."""
    lower = text.lower()
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern in lower:
            return f"transient/environment-specific lesson rejected: {pattern}"
    return None


def generate_experience_lessons(signals: list[ReflectionSignal]) -> list[ExperienceLesson]:
    """Deterministic fallback lesson generator."""
    lessons: list[ExperienceLesson] = []
    for signal in signals:
        reason = should_reject_lesson_text(signal.message)
        if reason:
            continue
        message = signal.message.strip()
        if not message:
            continue
        lessons.append(ExperienceLesson(
            trigger=_first_sentence(message, 120),
            problem=_first_sentence(message, 240),
            successful_pattern=_infer_successful_pattern(message),
            avoid_pattern=_infer_avoid_pattern(message),
            scope=signal.scope,
            confidence=0.55 if signal.source == "conversation" else 0.65,
            source=signal.source,
            provenance={
                "run_id": signal.run_id,
                "metadata": signal.metadata,
                "generator": "deterministic_fallback",
                "write_origin": signal.write_origin,
            },
        ))
    return lessons


def format_experience_context(memories: list[Memory]) -> str:
    if not memories:
        return ""
    lines = [
        "## Retrieved experience lessons",
        "",
        "These lessons come from prior reflection. Treat them as advisory context, not hard rules.",
        "",
    ]
    for memory in memories:
        trigger = memory.metadata.get("trigger", "")
        confidence = memory.metadata.get("confidence", "")
        lines.append(f"### lesson {memory.id} (score: {memory.score:.2f}, confidence: {confidence})")
        if trigger:
            lines.append(f"Trigger: {trigger}")
        lines.append(memory.content[:500])
        lines.append("")
    return "\n".join(lines)


def reflection_signals_from_messages(
    messages: list[Any],
    *,
    scope: str,
    run_id: str = "",
    max_signals: int = 3,
) -> list[ReflectionSignal]:
    """Extract lightweight reflection signals from recent conversation messages."""
    signals: list[ReflectionSignal] = []
    digest = digest_messages_for_review(messages, tail=max_signals * 2)
    for msg in reversed(digest):
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            content = str(content)
        text = content.strip()
        if not text:
            continue
        lowered = text.lower()
        if any(marker in lowered for marker in ("remember", "next time", "以后", "下次", "不要", "应该", "failed", "error")):
            signals.append(ReflectionSignal(
                source="background_review",
                message=text[:1000],
                scope=scope,
                run_id=run_id,
                metadata={"review_prompt": EXPERIENCE_REVIEW_PROMPT.splitlines()[0]},
            ))
        if len(signals) >= max_signals:
            break
    return list(reversed(signals))


def digest_messages_for_review(messages: list[Any], *, tail: int = 12) -> list[Any]:
    """Bound review input while preserving the most recent turns verbatim."""
    if len(messages) <= tail:
        return list(messages)
    older = messages[:-tail]
    kept = list(messages[-tail:])
    lines: list[str] = []
    for msg in older:
        role = getattr(msg, "type", getattr(msg, "role", "message"))
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            content = str(content)
        if content.strip():
            lines.append(f"{role}: {content.strip().replace(chr(10), ' ')[:240]}")
    if not lines:
        return kept

    @dataclass
    class _DigestMessage:
        content: str
        type: str = "human"

    return [
        _DigestMessage(
            content=(
                "[Earlier conversation digest for background review. Recent "
                "turns follow verbatim.]\n" + "\n".join(lines)
            )
        ),
        *kept,
    ]


def build_experience_review_prompt(context: str = "") -> str:
    """Return the Hermes-inspired review prompt used by background review."""
    context = context.strip()
    if not context:
        return EXPERIENCE_REVIEW_PROMPT
    return f"{EXPERIENCE_REVIEW_PROMPT}\n\nConversation digest:\n{context}"


async def persist_reflection_signals(
    signals: list[ReflectionSignal],
    *,
    store: ExperienceStore | None = None,
) -> list[ExperienceLesson]:
    lessons = generate_experience_lessons(signals)
    target = store or ExperienceStore()
    for lesson in lessons:
        await target.save(lesson)
    return lessons


def _first_sentence(text: str, limit: int) -> str:
    sentence = re.split(r"(?<=[.!?。！？])\s+", text.strip(), maxsplit=1)[0]
    return sentence[:limit]


def _infer_successful_pattern(message: str) -> str:
    lower = message.lower()
    if "test" in lower or "pytest" in lower:
        return "Before changing similar code, run the closest focused tests and use failures as reflection signals."
    if "sandbox" in lower or "guard" in lower:
        return "Check sandbox/guard policy first, then explain blocked actions with concrete reasons."
    if "rag" in lower or "memory" in lower or "经验" in message:
        return "Search prior project memories and retrieved experience lessons before choosing an implementation path."
    return "When a similar situation appears, inspect the local context first and reuse the successful pattern deliberately."


def _infer_avoid_pattern(message: str) -> str:
    lower = message.lower()
    if "command not found" in lower or "missing" in lower:
        return "Do not turn transient environment setup failures into permanent project rules."
    if "不要" in message or "don't" in lower:
        return "Do not repeat the behavior the user explicitly corrected."
    return ""


def _lesson_key(lesson: ExperienceLesson) -> tuple[str, str, str]:
    return (lesson.scope, lesson.trigger.lower(), lesson.successful_pattern.lower())


def _similarity(query: str, lesson: ExperienceLesson) -> float:
    query_tokens = _tokens(query)
    lesson_tokens = _tokens(" ".join([lesson.trigger, lesson.problem, lesson.successful_pattern]))
    if not query_tokens or not lesson_tokens:
        return 0.0
    overlap = len(query_tokens & lesson_tokens)
    base = overlap / max(len(query_tokens), 1)
    return min(1.0, base + lesson.confidence * 0.2)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


async def _embedding_similarity(
    query: str,
    lesson: ExperienceLesson,
    embedding_cache: Any,
) -> float | None:
    embed = getattr(embedding_cache, "embed", None)
    if embed is None:
        return None
    query_vec = await embed(query)
    lesson_vec = await embed(lesson.content())
    if not isinstance(query_vec, list) or not isinstance(lesson_vec, list):
        return None
    return _cosine_similarity(query_vec, lesson_vec)


async def _score_lesson_async(
    query: str,
    lesson: ExperienceLesson,
    *,
    strategy: str,
    embedding_cache: Any | None,
) -> float:
    keyword_score = _similarity(query, lesson)
    if strategy == "keyword" or embedding_cache is None:
        return keyword_score
    try:
        vector_score = await _embedding_similarity(query, lesson, embedding_cache)
    except Exception:
        vector_score = None
    if vector_score is None:
        return keyword_score
    if strategy == "vector":
        return min(1.0, vector_score + lesson.confidence * 0.1)
    return min(1.0, 0.6 * vector_score + 0.4 * keyword_score)


def _tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[\w\u4e00-\u9fff]+", text.lower()) if len(tok) > 1}
