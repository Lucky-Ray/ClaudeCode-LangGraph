"""Structured final output schema."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


RiskLevel = Literal["low", "medium", "high"]
ActionPriority = Literal["low", "normal", "high"]


@dataclass
class OutputArtifactRef:
    """Reference to an externally stored output artifact."""

    uri: str
    artifact_id: str = ""
    path: str = ""
    size_bytes: int = 0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutputArtifactRef:
        return cls(
            uri=str(data.get("uri", "")),
            artifact_id=str(data.get("artifact_id", "")),
            path=str(data.get("path", "")),
            size_bytes=int(data.get("size_bytes", 0) or 0),
            label=str(data.get("label", "")),
        )


@dataclass
class OutputActionItem:
    """Follow-up action suggested by the agent."""

    title: str
    detail: str = ""
    priority: ActionPriority = "normal"
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutputActionItem:
        priority = str(data.get("priority", "normal"))
        if priority not in {"low", "normal", "high"}:
            priority = "normal"
        return cls(
            title=str(data.get("title", "")),
            detail=str(data.get("detail", "")),
            priority=priority,  # type: ignore[arg-type]
            completed=bool(data.get("completed", False)),
        )


@dataclass
class RunSummary:
    """Machine-readable summary of the completed agent turn."""

    tool_call_count: int = 0
    tool_error_count: int = 0
    sandbox_violation_count: int = 0
    artifact_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSummary:
        return cls(
            tool_call_count=int(data.get("tool_call_count", 0) or 0),
            tool_error_count=int(data.get("tool_error_count", 0) or 0),
            sandbox_violation_count=int(data.get("sandbox_violation_count", 0) or 0),
            artifact_count=int(data.get("artifact_count", 0) or 0),
            input_tokens=int(data.get("input_tokens", 0) or 0),
            output_tokens=int(data.get("output_tokens", 0) or 0),
        )


@dataclass
class FinalOutput:
    """Stable schema for the final answer of an agent turn."""

    answer: str = ""
    summary: RunSummary = field(default_factory=RunSummary)
    risk_level: RiskLevel = "low"
    warnings: list[str] = field(default_factory=list)
    action_items: list[OutputActionItem] = field(default_factory=list)
    artifacts: list[OutputArtifactRef] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    audit_refs: list[str] = field(default_factory=list)
    schema_version: str = "final_output.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "answer": self.answer,
            "summary": self.summary.to_dict(),
            "risk_level": self.risk_level,
            "warnings": list(self.warnings),
            "action_items": [item.to_dict() for item in self.action_items],
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "evidence_refs": list(self.evidence_refs),
            "audit_refs": list(self.audit_refs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> FinalOutput | None:
        if data is None:
            return None
        risk_level = str(data.get("risk_level", "low"))
        if risk_level not in {"low", "medium", "high"}:
            risk_level = "low"
        return cls(
            schema_version=str(data.get("schema_version", "final_output.v1")),
            answer=str(data.get("answer", "")),
            summary=RunSummary.from_dict(data.get("summary", {}) or {}),
            risk_level=risk_level,  # type: ignore[arg-type]
            warnings=[str(item) for item in data.get("warnings", [])],
            action_items=[
                OutputActionItem.from_dict(item)
                for item in data.get("action_items", [])
                if isinstance(item, dict)
            ],
            artifacts=[
                OutputArtifactRef.from_dict(item)
                for item in data.get("artifacts", [])
                if isinstance(item, dict)
            ],
            evidence_refs=[str(item) for item in data.get("evidence_refs", [])],
            audit_refs=[str(item) for item in data.get("audit_refs", [])],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> FinalOutput | None:
        return cls.from_dict(json.loads(json_str))
