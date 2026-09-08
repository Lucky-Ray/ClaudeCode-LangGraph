"""Self-improvement data models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

RiskLevel = Literal["low", "medium", "high"]
SignalSource = Literal["eval", "pytest", "audit"]

if TYPE_CHECKING:
    from cc.self_improve.candidates import PatchCandidate


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class EvalSignal:
    """Failure signal collected from evals, pytest output, or audit traces."""

    source: SignalSource
    message: str
    scenario_id: str = ""
    assertion_type: str = ""
    file_path: str = ""
    related_tools: list[str] = field(default_factory=list)
    audit_execution_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalSignal:
        source = str(data.get("source", "pytest"))
        if source not in {"eval", "pytest", "audit"}:
            source = "pytest"
        return cls(
            source=source,  # type: ignore[arg-type]
            message=str(data.get("message", "")),
            scenario_id=str(data.get("scenario_id", "")),
            assertion_type=str(data.get("assertion_type", "")),
            file_path=str(data.get("file_path", "")),
            related_tools=[str(item) for item in data.get("related_tools", [])],
            audit_execution_id=str(data.get("audit_execution_id", "")),
        )


@dataclass
class PatchSuggestion:
    """Structured patch suggestion. It is never auto-applied by this phase."""

    title: str
    rationale: str
    target_files: list[str] = field(default_factory=list)
    risk_level: RiskLevel = "low"
    test_suggestions: list[str] = field(default_factory=list)
    signal_ids: list[str] = field(default_factory=list)
    suggestion_id: str = field(default_factory=lambda: f"sug-{uuid4().hex[:8]}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PatchSuggestion:
        risk = str(data.get("risk_level", "low"))
        if risk not in {"low", "medium", "high"}:
            risk = "low"
        return cls(
            suggestion_id=str(data.get("suggestion_id") or f"sug-{uuid4().hex[:8]}"),
            title=str(data.get("title", "")),
            rationale=str(data.get("rationale", "")),
            target_files=[str(item) for item in data.get("target_files", [])],
            risk_level=risk,  # type: ignore[arg-type]
            test_suggestions=[str(item) for item in data.get("test_suggestions", [])],
            signal_ids=[str(item) for item in data.get("signal_ids", [])],
        )


@dataclass
class SelfImproveRun:
    """Dry-run report for the self-improvement loop."""

    run_id: str = field(default_factory=lambda: f"self-improve-{uuid4().hex[:8]}")
    created_at: str = field(default_factory=_now_iso)
    signals: list[EvalSignal] = field(default_factory=list)
    suggestions: list[PatchSuggestion] = field(default_factory=list)
    patch_candidates: list["PatchCandidate"] = field(default_factory=list)
    guard_decisions: list[dict[str, Any]] = field(default_factory=list)
    audit_execution_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "signals": [signal.to_dict() for signal in self.signals],
            "suggestions": [suggestion.to_dict() for suggestion in self.suggestions],
            "patch_candidates": [candidate.to_dict() for candidate in self.patch_candidates],
            "guard_decisions": list(self.guard_decisions),
            "audit_execution_id": self.audit_execution_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelfImproveRun:
        from cc.self_improve.candidates import PatchCandidate

        return cls(
            run_id=str(data.get("run_id") or f"self-improve-{uuid4().hex[:8]}"),
            created_at=str(data.get("created_at") or _now_iso()),
            signals=[
                EvalSignal.from_dict(item)
                for item in data.get("signals", [])
                if isinstance(item, dict)
            ],
            suggestions=[
                PatchSuggestion.from_dict(item)
                for item in data.get("suggestions", [])
                if isinstance(item, dict)
            ],
            patch_candidates=[
                PatchCandidate.from_dict(item)
                for item in data.get("patch_candidates", [])
                if isinstance(item, dict)
            ],
            guard_decisions=[
                dict(item)
                for item in data.get("guard_decisions", [])
                if isinstance(item, dict)
            ],
            audit_execution_id=str(data.get("audit_execution_id", "")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> SelfImproveRun:
        return cls.from_dict(json.loads(json_str))
