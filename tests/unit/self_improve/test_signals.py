"""Tests for self-improvement signal collection."""

from __future__ import annotations


def test_collect_eval_signals_from_failed_assertion() -> None:
    from cc.eval_framework import Assertion, AssertionResult, EvalResult
    from cc.self_improve.signals import collect_eval_signals

    result = EvalResult(
        scenario_id="scenario-1",
        passed=False,
        assertion_results=[
            AssertionResult(
                assertion=Assertion(type="tool_called", args={"name": "bash"}),
                passed=False,
                message="Tool bash was NOT called",
            )
        ],
    )

    signals = collect_eval_signals([result])

    assert len(signals) == 1
    assert signals[0].source == "eval"
    assert signals[0].scenario_id == "scenario-1"
    assert signals[0].related_tools == ["bash"]


def test_collect_pytest_signals_from_summary() -> None:
    from cc.self_improve.signals import collect_pytest_signals

    output = """
FAILED tests/unit/foo/test_bar.py::test_example - AssertionError: expected ok
E AssertionError: expected ok
"""

    signals = collect_pytest_signals(output)

    assert len(signals) == 1
    assert signals[0].source == "pytest"
    assert signals[0].file_path == "tests/unit/foo/test_bar.py"
    assert "AssertionError" in signals[0].message
