"""Self-improvement dry-run runner and CLI helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from cc.audit.storage import AuditTraceStorage
from cc.audit.trace import AuditEntry, AuditTrace, GuardDecisionRecord
from cc.self_improve.candidates import generate_patch_candidates
from cc.self_improve.guard import evaluate_suggestions
from cc.self_improve.models import EvalSignal, SelfImproveRun
from cc.self_improve.signals import collect_pytest_signals
from cc.self_improve.storage import SelfImproveReportStorage
from cc.self_improve.suggest import generate_patch_suggestions


async def run_self_improve_dry_run(
    input_path: str | None = None,
    *,
    report_storage: SelfImproveReportStorage | None = None,
    audit_storage: AuditTraceStorage | None = None,
) -> SelfImproveRun:
    """Run the self-improvement loop in report-only dry-run mode."""
    signals = _load_signals(input_path)
    suggestions = generate_patch_suggestions(signals)
    decisions = evaluate_suggestions(suggestions)
    patch_candidates = generate_patch_candidates(suggestions, decisions)
    run = SelfImproveRun(
        signals=signals,
        suggestions=suggestions,
        patch_candidates=patch_candidates,
        guard_decisions=[decision.to_dict() for decision in decisions],
    )

    trace = _build_audit_trace(run)
    run.audit_execution_id = trace.execution_id

    audit_storage = audit_storage or AuditTraceStorage()
    await audit_storage.save(trace)
    report_storage = report_storage or SelfImproveReportStorage()
    await report_storage.save(run)
    return run


def render_run_markdown(run: SelfImproveRun) -> str:
    """Render a concise markdown dry-run report."""
    lines = [
        f"# SelfImprove Dry Run {run.run_id}",
        "",
        f"- signals: {len(run.signals)}",
        f"- suggestions: {len(run.suggestions)}",
        f"- patch candidates: {len(run.patch_candidates)}",
        f"- audit: {run.audit_execution_id or 'n/a'}",
        "",
    ]
    for suggestion in run.suggestions:
        lines.extend([
            f"## {suggestion.title}",
            f"- risk: {suggestion.risk_level}",
            f"- targets: {', '.join(suggestion.target_files) or 'unknown'}",
            f"- rationale: {suggestion.rationale}",
            f"- tests: {', '.join(suggestion.test_suggestions)}",
            "",
        ])
    for candidate in run.patch_candidates:
        lines.extend([
            f"## Patch Candidate {candidate.candidate_id}",
            f"- status: {candidate.status}",
            f"- valid: {candidate.validation.valid}",
            f"- apply: blocked ({candidate.apply_block_reason})",
            "```diff",
            candidate.diff[:2000],
            "```",
            "",
        ])
    return "\n".join(lines)


def _load_signals(input_path: str | None) -> list[EvalSignal]:
    if not input_path:
        return []
    text = Path(input_path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return collect_pytest_signals(text)
    if isinstance(data, dict) and isinstance(data.get("signals"), list):
        return [
            EvalSignal.from_dict(item)
            for item in data["signals"]
            if isinstance(item, dict)
        ]
    if isinstance(data, list):
        return [EvalSignal.from_dict(item) for item in data if isinstance(item, dict)]
    return []


def _build_audit_trace(run: SelfImproveRun) -> AuditTrace:
    timestamp = datetime.now(UTC)
    decisions = [
        GuardDecisionRecord(
            rule="self_improve:risk_gate",
            result="approve" if item["decision"] == "needs_approval" else ("deny" if item["decision"] == "report_only" else "pass"),
            detail=item["reason"],
        )
        for item in run.guard_decisions
    ]
    entry = AuditEntry(
        node="self_improve_dry_run",
        timestamp=timestamp,
        duration_ms=0,
        guard_decisions=decisions,
        state_delta={
            "signals": {"before": 0, "after": len(run.signals)},
            "suggestions": {"before": 0, "after": len(run.suggestions)},
            "patch_candidates": {"before": 0, "after": len(run.patch_candidates)},
        },
        tool_calls=[{
            "name": "self_improve_dry_run",
            "signals": [signal.to_dict() for signal in run.signals],
            "suggestions": [suggestion.to_dict() for suggestion in run.suggestions],
            "patch_candidates": [candidate.to_dict() for candidate in run.patch_candidates],
            "guard_decisions": run.guard_decisions,
        }],
    )
    trace = AuditTrace(
        execution_id=f"audit-{run.run_id}",
        plan_hash="self_improve_dry_run",
        compiled_graph="self_improve",
        guard_policy="self_improve",
        entries=[entry],
        started_at=timestamp,
        finished_at=timestamp,
        final_state="dry_run",
    )
    trace.guard_violations = [
        entry for decision in decisions if decision.result == "deny"
    ]
    return trace
