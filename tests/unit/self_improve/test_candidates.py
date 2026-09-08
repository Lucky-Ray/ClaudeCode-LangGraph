"""Tests for self-improvement patch candidates."""

from __future__ import annotations


def test_validate_unified_diff_accepts_basic_patch() -> None:
    from cc.self_improve.candidates import validate_unified_diff

    diff = "\n".join([
        "--- a/cc/foo.py",
        "+++ b/cc/foo.py",
        "@@ -1,1 +1,1 @@",
        "-old",
        "+new",
    ])

    result = validate_unified_diff(diff, ["cc/foo.py"])
    assert result.valid is True
    assert result.reasons == []


def test_validate_unified_diff_rejects_missing_hunk_and_wrong_target() -> None:
    from cc.self_improve.candidates import validate_unified_diff

    result = validate_unified_diff("--- a/cc/foo.py\n+++ b/cc/foo.py\n-old\n+new", ["cc/bar.py"])

    assert result.valid is False
    assert "missing hunk header" in result.reasons
    assert "diff target does not match suggestion target_files" in result.reasons


def test_generate_patch_candidates_skips_high_risk() -> None:
    from cc.self_improve.candidates import generate_patch_candidates
    from cc.self_improve.guard import evaluate_suggestions
    from cc.self_improve.models import PatchSuggestion

    low = PatchSuggestion(title="low", rationale="safe", target_files=["cc/foo.py"], risk_level="low")
    medium = PatchSuggestion(title="medium", rationale="review", target_files=["cc/bar.py"], risk_level="medium")
    high = PatchSuggestion(title="high", rationale="guard", target_files=["cc/guard/policy.py"], risk_level="high")
    suggestions = [low, medium, high]

    candidates = generate_patch_candidates(suggestions, evaluate_suggestions(suggestions))

    assert [candidate.suggestion_id for candidate in candidates] == [low.suggestion_id, medium.suggestion_id]
    assert [candidate.status for candidate in candidates] == ["candidate", "needs_approval"]
    assert all(candidate.apply_allowed is False for candidate in candidates)
