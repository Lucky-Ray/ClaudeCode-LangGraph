"""Audit trace data models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from cc.output.schema import FinalOutput


@dataclass
class GuardDecisionRecord:
    """Single guard rule evaluation result."""

    rule: str
    result: str
    detail: str = ""


@dataclass
class AuditEntry:
    """One node execution record within an audit trace."""

    node: str
    timestamp: datetime
    duration_ms: int
    guard_decisions: list[GuardDecisionRecord] = field(default_factory=list)
    state_delta: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    token_usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditTrace:
    """Full execution audit trace bound to a plan and guard policy."""

    execution_id: str
    plan_hash: str
    compiled_graph: str
    guard_policy: str
    entries: list[AuditEntry] = field(default_factory=list)
    guard_violations: list[AuditEntry] = field(default_factory=list)
    total_tokens: int = 0
    final_state: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None
    final_output: FinalOutput | None = None

    def to_json(self) -> str:
        """Serialize trace to JSON string."""
        return json.dumps(self._to_dict(), default=str)

    @classmethod
    def from_json(cls, json_str: str) -> AuditTrace:
        """Deserialize trace from JSON string."""
        data = json.loads(json_str)
        entries = [_entry_from_dict(e) for e in data.get("entries", [])]
        violations = [_entry_from_dict(e) for e in data.get("guard_violations", [])]
        return cls(
            execution_id=data["execution_id"],
            plan_hash=data.get("plan_hash", ""),
            compiled_graph=data.get("compiled_graph", "default"),
            guard_policy=data.get("guard_policy", ""),
            entries=entries,
            guard_violations=violations,
            total_tokens=data.get("total_tokens", 0),
            final_state=data.get("final_state", ""),
            started_at=_parse_dt(data.get("started_at")),
            finished_at=_parse_dt(data.get("finished_at")),
            final_output=FinalOutput.from_dict(data.get("final_output")),
        )

    def _to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "plan_hash": self.plan_hash,
            "compiled_graph": self.compiled_graph,
            "guard_policy": self.guard_policy,
            "entries": [_entry_to_dict(e) for e in self.entries],
            "guard_violations": [_entry_to_dict(e) for e in self.guard_violations],
            "total_tokens": self.total_tokens,
            "final_state": self.final_state,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "final_output": self.final_output.to_dict() if self.final_output else None,
        }


def _entry_to_dict(entry: AuditEntry) -> dict[str, Any]:
    return {
        "node": entry.node,
        "timestamp": entry.timestamp.isoformat(),
        "duration_ms": entry.duration_ms,
        "guard_decisions": [asdict(g) for g in entry.guard_decisions],
        "state_delta": entry.state_delta,
        "tool_calls": entry.tool_calls,
        "token_usage": entry.token_usage,
    }


def _entry_from_dict(data: dict[str, Any]) -> AuditEntry:
    guard_decisions = [
        GuardDecisionRecord(**g) for g in data.get("guard_decisions", [])
    ]
    return AuditEntry(
        node=data["node"],
        timestamp=_parse_dt(data["timestamp"]) or datetime.now(UTC),
        duration_ms=data.get("duration_ms", 0),
        guard_decisions=guard_decisions,
        state_delta=data.get("state_delta", {}),
        tool_calls=data.get("tool_calls", []),
        token_usage=data.get("token_usage", {}),
    )


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
