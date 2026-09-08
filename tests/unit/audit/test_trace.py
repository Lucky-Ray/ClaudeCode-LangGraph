"""Tests for audit trace serialization."""

from __future__ import annotations

from datetime import datetime

import pytest


class TestAuditTrace:
    def test_to_json_from_json_roundtrip(self) -> None:
        from cc.audit.trace import AuditEntry, AuditTrace, GuardDecisionRecord

        entry = AuditEntry(
            node="tools",
            timestamp=datetime(2026, 6, 15, 10, 0, 0),
            duration_ms=42,
            guard_decisions=[GuardDecisionRecord(rule="scope", result="deny", detail="blocked")],
            state_delta={"turn_count": {"before": 1, "after": 2}},
            tool_calls=[{"name": "bash"}],
            token_usage={"input_tokens": 100},
        )
        trace = AuditTrace(
            execution_id="exec-001",
            plan_hash="abc123",
            compiled_graph="batch_refactor",
            guard_policy="batch_refactor",
            entries=[entry],
            guard_violations=[entry],
            total_tokens=500,
            final_state="completed",
            started_at=datetime(2026, 6, 15, 10, 0, 0),
            finished_at=datetime(2026, 6, 15, 10, 1, 0),
        )
        restored = AuditTrace.from_json(trace.to_json())
        assert restored.execution_id == "exec-001"
        assert restored.plan_hash == "abc123"
        assert len(restored.entries) == 1
        assert restored.entries[0].node == "tools"
        assert len(restored.guard_violations) == 1
        assert restored.total_tokens == 500

    def test_final_output_roundtrip_and_old_trace_compat(self) -> None:
        from cc.audit.trace import AuditTrace
        from cc.output.schema import FinalOutput

        trace = AuditTrace(
            execution_id="exec-final",
            plan_hash="abc123",
            compiled_graph="default",
            guard_policy="default",
            final_output=FinalOutput(answer="done"),
        )
        restored = AuditTrace.from_json(trace.to_json())
        assert restored.final_output is not None
        assert restored.final_output.answer == "done"

        old_restored = AuditTrace.from_json('{"execution_id":"old","entries":[]}')
        assert old_restored.final_output is None

    def test_rag_tool_call_metadata_roundtrip(self) -> None:
        from cc.audit.trace import AuditEntry, AuditTrace

        entry = AuditEntry(
            node="tools",
            timestamp=datetime(2026, 7, 3, 12, 0, 0),
            duration_ms=1,
            tool_calls=[{
                "name": "memory_search",
                "rag": {
                    "evidence_count": 1,
                    "evidence_pack": {
                        "items": [{"evidence_id": "m1", "source": "project", "score": 0.9, "snippet": "hello", "scope": "/p", "metadata": {}}],
                        "hops": [{"hop": 1, "result_count": 1}],
                        "truncated": False,
                    },
                },
            }],
        )
        trace = AuditTrace(
            execution_id="rag-1",
            plan_hash="hash",
            compiled_graph="default",
            guard_policy="",
            entries=[entry],
        )

        restored = AuditTrace.from_json(trace.to_json())

        rag = restored.entries[0].tool_calls[0]["rag"]
        assert rag["evidence_count"] == 1
        assert rag["evidence_pack"]["hops"][0]["hop"] == 1
