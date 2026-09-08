"""Tests for audit trace recorder and storage."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


class TestAuditTraceRecorder:
    @pytest.mark.asyncio
    async def test_record_node_start_end(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder

        recorder = AuditTraceRecorder(execution_id="test-1", plan_hash="hash1")
        token = await recorder.begin_node("agent", {"turn_count": 0, "messages": []})
        await recorder.end_node("agent", {"turn_count": 1, "messages": ["msg"]}, token=token)
        trace = recorder.finalize("completed", total_tokens=100)
        assert len(trace.entries) == 1
        assert trace.entries[0].node == "agent"
        assert "turn_count" in trace.entries[0].state_delta

    @pytest.mark.asyncio
    async def test_repeated_node_invocations_not_overwritten(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder

        recorder = AuditTraceRecorder(execution_id="test-loop")
        t1 = await recorder.begin_node("compact_check", {"turn_count": 0})
        await recorder.end_node("compact_check", {"turn_count": 0}, token=t1)
        t2 = await recorder.begin_node("compact_check", {"turn_count": 1})
        await recorder.end_node("compact_check", {"turn_count": 2}, token=t2)
        trace = recorder.finalize("completed")
        assert len(trace.entries) == 2
        assert trace.entries[0].node == "compact_check"
        assert trace.entries[1].node == "compact_check"

    @pytest.mark.asyncio
    async def test_guard_violation_recorded(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder
        from cc.guard.policy import GuardDecision

        recorder = AuditTraceRecorder(execution_id="test-2")
        decision = GuardDecision(decision="deny", reasons=["blocked"], policy="test")
        token = await recorder.begin_node("tools", {})
        await recorder.end_node("tools", {}, token=token, guard_decisions=[decision])
        trace = recorder.finalize("denied")
        assert len(trace.guard_violations) == 1

    def test_finalize_can_attach_final_output(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder
        from cc.output.schema import FinalOutput

        recorder = AuditTraceRecorder(execution_id="test-final")
        trace = recorder.finalize("completed", final_output=FinalOutput(answer="done"))
        assert trace.final_output is not None
        assert trace.final_output.answer == "done"


class TestAuditTraceStorage:
    @pytest.mark.asyncio
    async def test_save_and_get_trace(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder
        from cc.audit.storage import AuditTraceStorage

        with tempfile.TemporaryDirectory() as tmp:
            storage = AuditTraceStorage(base_dir=tmp)
            recorder = AuditTraceRecorder(execution_id="store-test", guard_policy="default")
            token = await recorder.begin_node("agent", {"messages": []})
            await recorder.end_node("agent", {"messages": ["x"]}, token=token)
            trace = recorder.finalize("completed", total_tokens=50)
            await storage.save(trace)

            loaded = await storage.get_trace("store-test")
            assert loaded is not None
            assert loaded.execution_id == "store-test"
            assert len(loaded.entries) == 1

    @pytest.mark.asyncio
    async def test_save_and_get_trace_with_final_output(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder
        from cc.audit.storage import AuditTraceStorage
        from cc.output.schema import FinalOutput

        with tempfile.TemporaryDirectory() as tmp:
            storage = AuditTraceStorage(base_dir=tmp)
            recorder = AuditTraceRecorder(execution_id="store-final")
            await storage.save(recorder.finalize("completed", final_output=FinalOutput(answer="done")))

            loaded = await storage.get_trace("store-final")
            assert loaded is not None
            assert loaded.final_output is not None
            assert loaded.final_output.answer == "done"

    @pytest.mark.asyncio
    async def test_list_traces_with_policy_filter(self) -> None:
        from cc.audit.recorder import AuditTraceRecorder
        from cc.audit.storage import AuditTraceStorage

        with tempfile.TemporaryDirectory() as tmp:
            storage = AuditTraceStorage(base_dir=tmp)
            for i, policy in enumerate(["default", "batch_refactor"]):
                r = AuditTraceRecorder(execution_id=f"list-{i}", guard_policy=policy)
                await storage.save(r.finalize("done"))
            traces = await storage.list_traces(policy="default")
            assert all(t.guard_policy == "default" for t in traces)


class TestNullAuditRecorder:
    @pytest.mark.asyncio
    async def test_null_recorder_zero_overhead(self) -> None:
        from cc.audit.recorder import NullAuditRecorder

        recorder = NullAuditRecorder()
        await recorder.begin_node("agent", {})
        await recorder.end_node("agent", {})
        assert recorder.finalize("done") is None


class TestAuditIntegration:
    @pytest.mark.asyncio
    async def test_with_audit_wraps_node(self) -> None:
        from cc.audit.integration import with_audit
        from cc.audit.recorder import AuditTraceRecorder, set_audit_recorder

        recorder = AuditTraceRecorder(execution_id="wrap-test")
        set_audit_recorder(recorder)

        async def dummy_node(state: dict, config: dict) -> dict:
            return {"turn_count": state.get("turn_count", 0) + 1}

        wrapped = with_audit("dummy", dummy_node)
        await wrapped({"turn_count": 0}, {})
        trace = recorder.finalize("done")
        assert len(trace.entries) == 1
        assert trace.entries[0].node == "dummy"
