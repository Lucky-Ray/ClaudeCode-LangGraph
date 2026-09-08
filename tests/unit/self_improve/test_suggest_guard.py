"""Tests for self-improvement suggestions and guard decisions."""

from __future__ import annotations


def test_suggestion_risk_classification_low_medium_high() -> None:
    from cc.self_improve.models import EvalSignal
    from cc.self_improve.suggest import classify_signal_risk, generate_patch_suggestions

    low = EvalSignal(source="pytest", message="simple assertion failed")
    medium = EvalSignal(source="pytest", message="api timeout error")
    high = EvalSignal(source="audit", message="sandbox guard denied command")

    assert classify_signal_risk(low) == "low"
    assert classify_signal_risk(medium) == "medium"
    assert classify_signal_risk(high) == "high"

    suggestions = generate_patch_suggestions([low, medium, high])
    assert [s.risk_level for s in suggestions] == ["low", "medium", "high"]


def test_guard_blocks_high_risk_and_requires_approval_for_medium() -> None:
    from cc.self_improve.guard import evaluate_suggestions
    from cc.self_improve.models import PatchSuggestion

    decisions = evaluate_suggestions([
        PatchSuggestion(title="low", rationale="", risk_level="low"),
        PatchSuggestion(title="medium", rationale="", risk_level="medium"),
        PatchSuggestion(title="high", rationale="", risk_level="high"),
    ])

    assert [d.decision for d in decisions] == ["candidate", "needs_approval", "report_only"]
