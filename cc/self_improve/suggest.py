"""Deterministic patch suggestion generation."""

from __future__ import annotations

from cc.self_improve.models import EvalSignal, PatchSuggestion, RiskLevel

_HIGH_RISK_TERMS = ("security", "permission", "credential", "auth", "sandbox", "guard", "delete", "destructive")
_MEDIUM_RISK_TERMS = ("api", "stream", "audit", "storage", "tool", "timeout", "error")


def generate_patch_suggestions(signals: list[EvalSignal]) -> list[PatchSuggestion]:
    """Generate deterministic suggestions without calling an LLM."""
    suggestions: list[PatchSuggestion] = []
    for index, signal in enumerate(signals):
        risk = classify_signal_risk(signal)
        target_files = _infer_target_files(signal)
        title = _suggestion_title(signal)
        suggestions.append(PatchSuggestion(
            title=title,
            rationale=signal.message or "Failure signal requires investigation.",
            target_files=target_files,
            risk_level=risk,
            test_suggestions=_test_suggestions(signal, target_files),
            signal_ids=[f"{signal.source}:{signal.scenario_id or index}"],
        ))
    return suggestions


def classify_signal_risk(signal: EvalSignal) -> RiskLevel:
    text = " ".join([
        signal.message,
        signal.assertion_type,
        signal.file_path,
        " ".join(signal.related_tools),
    ]).lower()
    if any(term in text for term in _HIGH_RISK_TERMS):
        return "high"
    if any(term in text for term in _MEDIUM_RISK_TERMS):
        return "medium"
    return "low"


def _suggestion_title(signal: EvalSignal) -> str:
    if signal.source == "pytest":
        return f"Investigate failing test {signal.scenario_id or signal.file_path}".strip()
    if signal.source == "eval":
        return f"Adjust behavior for eval {signal.scenario_id or 'failure'}"
    return f"Review audit violation {signal.audit_execution_id or signal.scenario_id}".strip()


def _infer_target_files(signal: EvalSignal) -> list[str]:
    if signal.file_path:
        return [signal.file_path]
    targets: list[str] = []
    for tool in signal.related_tools:
        name = tool.lower()
        if name:
            targets.append(f"cc/tools/{name}")
    if signal.source == "eval":
        targets.append("cc/eval_framework.py")
    if signal.source == "audit":
        targets.append("cc/audit/")
    return sorted(set(targets))


def _test_suggestions(signal: EvalSignal, target_files: list[str]) -> list[str]:
    if signal.source == "pytest" and signal.file_path:
        return [f"rtk pytest {signal.file_path}"]
    if signal.source == "eval":
        return ["rtk pytest tests/unit/api/test_eval_framework.py"]
    if any(path.startswith("cc/audit") for path in target_files):
        return ["rtk pytest tests/unit/audit"]
    return ["rtk pytest tests/unit"]
