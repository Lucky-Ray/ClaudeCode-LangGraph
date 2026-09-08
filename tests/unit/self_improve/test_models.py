"""Tests for self-improvement models."""

from __future__ import annotations


def test_self_improve_run_roundtrip() -> None:
    from cc.self_improve.candidates import PatchCandidate, PatchValidationResult
    from cc.self_improve.models import EvalSignal, PatchSuggestion, SelfImproveRun

    run = SelfImproveRun(
        run_id="run-1",
        signals=[EvalSignal(source="pytest", message="AssertionError", scenario_id="test_x")],
        suggestions=[PatchSuggestion(title="Fix test", rationale="failing assertion", risk_level="low")],
        patch_candidates=[
            PatchCandidate(
                suggestion_id="sug-1",
                title="Fix test",
                target_files=["cc/foo.py"],
                diff="--- a/cc/foo.py\n+++ b/cc/foo.py\n@@ -1,1 +1,1 @@\n-old\n+new\n",
                status="candidate",
                validation=PatchValidationResult(valid=True),
            )
        ],
        guard_decisions=[{"decision": "candidate"}],
        audit_execution_id="audit-run-1",
    )

    restored = SelfImproveRun.from_json(run.to_json())

    assert restored.run_id == "run-1"
    assert restored.signals[0].source == "pytest"
    assert restored.suggestions[0].risk_level == "low"
    assert restored.patch_candidates[0].status == "candidate"
    assert restored.patch_candidates[0].validation.valid is True
    assert restored.guard_decisions[0]["decision"] == "candidate"
