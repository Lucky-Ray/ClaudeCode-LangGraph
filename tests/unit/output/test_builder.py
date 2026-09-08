"""Tests for FinalOutput builder."""

from __future__ import annotations

from datetime import datetime


def test_builder_uses_last_assistant_message_without_audit() -> None:
    from cc.output.builder import build_final_output

    output = build_final_output([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "final answer"},
    ])

    assert output.answer == "final answer"
    assert output.summary.tool_call_count == 0
    assert output.risk_level == "low"


def test_builder_summarizes_artifacts_errors_and_sandbox_violations() -> None:
    from cc.audit.trace import AuditEntry, AuditTrace, GuardDecisionRecord
    from cc.models.messages import Usage
    from cc.output.builder import build_final_output

    entry = AuditEntry(
        node="tools",
        timestamp=datetime(2026, 7, 3, 10, 0, 0),
        duration_ms=1,
        guard_decisions=[GuardDecisionRecord(rule="bash:sandbox:restricted", result="deny")],
        tool_calls=[
            {
                "name": "bash",
                "error": True,
                "sandbox": {"allowed": False, "backend": "restricted"},
                "artifact": {
                    "uri": "artifact://out",
                    "artifact_id": "out",
                    "path": "/tmp/out.txt",
                    "size_bytes": 8,
                },
            }
        ],
    )
    trace = AuditTrace(
        execution_id="exec-1",
        plan_hash="hash",
        compiled_graph="default",
        guard_policy="default",
        entries=[entry],
        guard_violations=[entry],
    )

    output = build_final_output(
        [{"type": "AIMessage", "content": [{"type": "text", "text": "done"}]}],
        audit_trace=trace,
        usage=Usage(input_tokens=7, output_tokens=9),
    )

    assert output.answer == "done"
    assert output.summary.tool_call_count == 1
    assert output.summary.tool_error_count == 1
    assert output.summary.sandbox_violation_count == 1
    assert output.summary.artifact_count == 1
    assert output.summary.input_tokens == 7
    assert output.summary.output_tokens == 9
    assert output.artifacts[0].uri == "artifact://out"
    assert output.risk_level == "high"
    assert output.audit_refs == ["exec-1"]
