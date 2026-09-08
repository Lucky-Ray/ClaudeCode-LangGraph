"""Tests for self-improvement dry-run execution."""

from __future__ import annotations


async def test_dry_run_writes_report_and_audit(tmp_path) -> None:
    from cc.audit.storage import AuditTraceStorage
    from cc.self_improve.dry_run import run_self_improve_dry_run
    from cc.self_improve.storage import SelfImproveReportStorage

    input_file = tmp_path / "pytest.txt"
    input_file.write_text(
        "FAILED tests/unit/foo/test_bar.py::test_example - AssertionError: expected ok\n",
        encoding="utf-8",
    )
    report_storage = SelfImproveReportStorage(base_dir=str(tmp_path / "reports"))
    audit_storage = AuditTraceStorage(base_dir=str(tmp_path / "audit"))

    run = await run_self_improve_dry_run(
        str(input_file),
        report_storage=report_storage,
        audit_storage=audit_storage,
    )

    assert len(run.signals) == 1
    assert len(run.suggestions) == 1
    assert len(run.patch_candidates) == 1
    assert run.patch_candidates[0].apply_allowed is False
    assert run.audit_execution_id.startswith("audit-self-improve-")

    reports = await report_storage.list_reports()
    assert reports[0].run_id == run.run_id

    trace = await audit_storage.get_trace(run.audit_execution_id)
    assert trace is not None
    assert trace.compiled_graph == "self_improve"
    assert trace.entries[0].node == "self_improve_dry_run"
    assert trace.entries[0].tool_calls[0]["patch_candidates"][0]["validation"]["valid"] is True
