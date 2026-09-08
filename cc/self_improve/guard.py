"""Guard policy for self-improvement suggestions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from cc.self_improve.models import PatchSuggestion

SelfImproveDecision = Literal["candidate", "needs_approval", "report_only"]


@dataclass
class SelfImproveGuardDecisionRecord:
    """Guard decision for a self-improvement patch suggestion."""

    suggestion_id: str
    decision: SelfImproveDecision
    risk_level: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def evaluate_suggestion(suggestion: PatchSuggestion) -> SelfImproveGuardDecisionRecord:
    """Classify what can happen to a suggestion in this conservative phase."""
    if suggestion.risk_level == "high":
        return SelfImproveGuardDecisionRecord(
            suggestion_id=suggestion.suggestion_id,
            decision="report_only",
            risk_level=suggestion.risk_level,
            reason="High-risk suggestions are report-only and must not be auto-applied.",
        )
    if suggestion.risk_level == "medium":
        return SelfImproveGuardDecisionRecord(
            suggestion_id=suggestion.suggestion_id,
            decision="needs_approval",
            risk_level=suggestion.risk_level,
            reason="Medium-risk suggestions require human confirmation.",
        )
    return SelfImproveGuardDecisionRecord(
        suggestion_id=suggestion.suggestion_id,
        decision="candidate",
        risk_level=suggestion.risk_level,
        reason="Low-risk suggestion can enter the candidate queue after review.",
    )


def evaluate_suggestions(suggestions: list[PatchSuggestion]) -> list[SelfImproveGuardDecisionRecord]:
    return [evaluate_suggestion(suggestion) for suggestion in suggestions]
