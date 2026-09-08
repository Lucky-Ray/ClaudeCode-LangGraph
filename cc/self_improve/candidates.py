"""Read-only patch candidate generation for self-improvement reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from uuid import uuid4

from cc.self_improve.guard import SelfImproveGuardDecisionRecord
from cc.self_improve.models import PatchSuggestion

CandidateStatus = Literal["candidate", "needs_approval", "blocked"]


@dataclass
class PatchValidationResult:
    """Validation result for a proposed unified diff."""

    valid: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatchValidationResult":
        return cls(
            valid=bool(data.get("valid", False)),
            reasons=[str(item) for item in data.get("reasons", [])],
        )


@dataclass
class PatchCandidate:
    """A patch candidate that is safe to display but never auto-applied."""

    suggestion_id: str
    title: str
    target_files: list[str]
    diff: str
    status: CandidateStatus
    validation: PatchValidationResult
    apply_allowed: bool = False
    apply_block_reason: str = "Patch candidates are read-only in this phase."
    candidate_id: str = field(default_factory=lambda: f"patch-{uuid4().hex[:8]}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["validation"] = self.validation.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatchCandidate":
        status = str(data.get("status", "blocked"))
        if status not in {"candidate", "needs_approval", "blocked"}:
            status = "blocked"
        validation_data = data.get("validation", {})
        return cls(
            candidate_id=str(data.get("candidate_id") or f"patch-{uuid4().hex[:8]}"),
            suggestion_id=str(data.get("suggestion_id", "")),
            title=str(data.get("title", "")),
            target_files=[str(item) for item in data.get("target_files", [])],
            diff=str(data.get("diff", "")),
            status=status,  # type: ignore[arg-type]
            validation=PatchValidationResult.from_dict(validation_data if isinstance(validation_data, dict) else {}),
            apply_allowed=bool(data.get("apply_allowed", False)),
            apply_block_reason=str(data.get("apply_block_reason", "Patch candidates are read-only in this phase.")),
        )


def validate_unified_diff(diff: str, target_files: list[str] | None = None) -> PatchValidationResult:
    """Perform conservative structural validation for display-only unified diffs."""
    reasons: list[str] = []
    lines = diff.splitlines()
    if not diff.strip():
        reasons.append("diff is empty")
    if "GIT binary patch" in diff or any(line.startswith("Binary files ") for line in lines):
        reasons.append("binary patches are not supported")
    if not any(line.startswith("--- ") for line in lines):
        reasons.append("missing old-file header")
    if not any(line.startswith("+++ ") for line in lines):
        reasons.append("missing new-file header")
    if not any(line.startswith("@@") for line in lines):
        reasons.append("missing hunk header")
    if target_files:
        headers = [line[4:].strip() for line in lines if line.startswith("+++ ")]
        normalized_headers = {_strip_diff_prefix(header) for header in headers if header != "/dev/null"}
        normalized_targets = {_strip_diff_prefix(path) for path in target_files}
        if normalized_headers and normalized_targets and not normalized_headers.intersection(normalized_targets):
            reasons.append("diff target does not match suggestion target_files")
    return PatchValidationResult(valid=not reasons, reasons=reasons)


def generate_patch_candidates(
    suggestions: list[PatchSuggestion],
    guard_decisions: list[SelfImproveGuardDecisionRecord],
) -> list[PatchCandidate]:
    """Generate deterministic read-only patch candidates for non-high-risk suggestions."""
    decisions_by_id = {decision.suggestion_id: decision for decision in guard_decisions}
    candidates: list[PatchCandidate] = []
    for suggestion in suggestions:
        decision = decisions_by_id.get(suggestion.suggestion_id)
        if decision is None or decision.decision == "report_only":
            continue
        status: CandidateStatus = "needs_approval" if decision.decision == "needs_approval" else "candidate"
        diff = _render_explain_only_diff(suggestion)
        validation = validate_unified_diff(diff, suggestion.target_files)
        if not validation.valid:
            status = "blocked"
        candidates.append(PatchCandidate(
            suggestion_id=suggestion.suggestion_id,
            title=suggestion.title,
            target_files=list(suggestion.target_files),
            diff=diff,
            status=status,
            validation=validation,
            apply_allowed=False,
            apply_block_reason=_apply_block_reason(status),
        ))
    return candidates


def _render_explain_only_diff(suggestion: PatchSuggestion) -> str:
    target = suggestion.target_files[0] if suggestion.target_files else "UNRESOLVED_TARGET.md"
    return "\n".join([
        f"--- a/{target}",
        f"+++ b/{target}",
        "@@ -1,1 +1,1 @@",
        "-# TODO: investigate failing behavior",
        f"+# Suggested review: {suggestion.title}",
        f"+# Rationale: {suggestion.rationale}",
        "",
    ])


def _apply_block_reason(status: CandidateStatus) -> str:
    if status == "needs_approval":
        return "Medium-risk patch candidates require human approval and are not auto-applied."
    if status == "blocked":
        return "Patch candidate failed validation and is display-only."
    return "Patch candidates are read-only in this phase and are not auto-applied."


def _strip_diff_prefix(path: str) -> str:
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path
