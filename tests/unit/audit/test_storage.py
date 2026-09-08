"""Tests for audit trace storage statistics."""

from __future__ import annotations

from datetime import UTC, datetime

from cc.audit.storage import AuditTraceStorage
from cc.audit.trace import AuditEntry, AuditTrace, GuardDecisionRecord
from cc.audit.recorder import AuditTraceRecorder


def _trace(execution_id: str, backend: str, *, denied: bool = False) -> AuditTrace:
    entry = AuditEntry(
        node="tools",
        timestamp=datetime.now(UTC),
        duration_ms=12,
        guard_decisions=[
            GuardDecisionRecord(rule="bash:sandbox", result="deny", detail="blocked")
        ] if denied else [],
        tool_calls=[{
            "name": "Bash",
            "error": denied,
            "sandbox": {
                "backend": backend,
                "allowed": not denied,
                "reason": "blocked" if denied else None,
                "effective_cwd": None,
                "timeout_ms": 1000,
            },
        }],
    )
    return AuditTrace(
        execution_id=execution_id,
        plan_hash="",
        compiled_graph="default",
        guard_policy="test",
        entries=[entry],
        guard_violations=[entry] if denied else [],
        started_at=datetime.now(UTC),
        final_state="failed" if denied else "completed",
    )


class TestAuditTraceStorageStats:
    async def test_get_stats_counts_sandbox_backends(self, tmp_path) -> None:
        storage = AuditTraceStorage(base_dir=str(tmp_path))
        await storage.save(_trace("t1", "restricted"))
        await storage.save(_trace("t2", "docker", denied=True))
        await storage.save(_trace("t3", "restricted", denied=True))

        stats = await storage.get_stats()

        assert stats["by_sandbox_backend"] == {"restricted": 2, "docker": 1}
        assert stats["total_violations"] == 2
        assert stats["by_tool"] == {"Bash": 2}

    async def test_roundtrip_preserves_sandbox_metadata(self, tmp_path) -> None:
        storage = AuditTraceStorage(base_dir=str(tmp_path))
        await storage.save(_trace("t1", "docker", denied=True))

        loaded = await storage.get_trace("t1")

        assert loaded is not None
        sandbox = loaded.entries[0].tool_calls[0]["sandbox"]
        assert sandbox["backend"] == "docker"
        assert sandbox["allowed"] is False


class TestAuditTraceRecorderSandbox:
    async def test_sandbox_deny_becomes_guard_violation(self) -> None:
        recorder = AuditTraceRecorder(execution_id="exec-1")
        token = await recorder.begin_node("tools", {"messages": []})

        await recorder.end_node(
            "tools",
            {"messages": []},
            token=token,
            tool_calls=[{
                "name": "Bash",
                "error": True,
                "sandbox": {
                    "backend": "restricted",
                    "allowed": False,
                    "reason": "command denied by sandbox policy: rm",
                    "effective_cwd": None,
                    "timeout_ms": 1000,
                },
            }],
        )

        assert len(recorder.trace.guard_violations) == 1
        decision = recorder.trace.entries[0].guard_decisions[0]
        assert decision.rule == "bash:sandbox:restricted"
        assert decision.result == "deny"
        assert decision.detail == "command denied by sandbox policy: rm"
