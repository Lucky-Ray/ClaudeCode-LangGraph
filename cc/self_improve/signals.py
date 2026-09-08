"""Collect failure signals for self-improvement dry-runs."""

from __future__ import annotations

import re
from typing import Any

from cc.self_improve.models import EvalSignal


def collect_eval_signals(results: list[Any]) -> list[EvalSignal]:
    """Convert failed EvalResult objects into self-improvement signals."""
    signals: list[EvalSignal] = []
    for result in results:
        if getattr(result, "passed", False):
            continue
        scenario_id = str(getattr(result, "scenario_id", ""))
        error = getattr(result, "error", None)
        if error:
            signals.append(EvalSignal(source="eval", scenario_id=scenario_id, message=str(error)))
        for assertion_result in getattr(result, "assertion_results", []) or []:
            if getattr(assertion_result, "passed", False):
                continue
            assertion = getattr(assertion_result, "assertion", None)
            assertion_type = str(getattr(assertion, "type", ""))
            args = getattr(assertion, "args", {}) or {}
            tools = [str(args["name"])] if "name" in args else []
            signals.append(EvalSignal(
                source="eval",
                scenario_id=scenario_id,
                assertion_type=assertion_type,
                message=str(getattr(assertion_result, "message", "")),
                related_tools=tools,
            ))
    return signals


_PYTEST_FAILURE_RE = re.compile(r"^FAILED\s+(?P<path>[^\s:]+)(?:::|::)(?P<test>[^\s]+)")
_PYTEST_ASSERT_RE = re.compile(r"^E\s+(?P<message>AssertionError:.*|[A-Za-z_]+Error:.*)")


def collect_pytest_signals(output: str) -> list[EvalSignal]:
    """Extract failure signals from pytest text output."""
    signals: list[EvalSignal] = []
    current_file = ""
    current_test = ""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        failed = _PYTEST_FAILURE_RE.match(line)
        if failed:
            current_file = failed.group("path")
            current_test = failed.group("test")
            signals.append(EvalSignal(
                source="pytest",
                scenario_id=current_test,
                file_path=current_file,
                message=f"pytest failure: {current_test}",
            ))
            continue
        assertion = _PYTEST_ASSERT_RE.match(line)
        if assertion:
            message = assertion.group("message")
            if signals and signals[-1].source == "pytest" and signals[-1].scenario_id == current_test:
                signals[-1].message = message
            else:
                signals.append(EvalSignal(
                    source="pytest",
                    scenario_id=current_test,
                    file_path=current_file,
                    message=message,
                ))
    return signals


def collect_audit_signals(trace: Any) -> list[EvalSignal]:
    """Collect denied guard/tool decisions from an AuditTrace-like object."""
    signals: list[EvalSignal] = []
    execution_id = str(getattr(trace, "execution_id", ""))
    for entry in getattr(trace, "guard_violations", []) or []:
        node = str(getattr(entry, "node", ""))
        tools = [
            str(call.get("name", ""))
            for call in getattr(entry, "tool_calls", []) or []
            if isinstance(call, dict) and call.get("name")
        ]
        for decision in getattr(entry, "guard_decisions", []) or []:
            if getattr(decision, "result", "") != "deny":
                continue
            signals.append(EvalSignal(
                source="audit",
                scenario_id=node,
                message=str(getattr(decision, "detail", "")),
                assertion_type=str(getattr(decision, "rule", "")),
                related_tools=tools,
                audit_execution_id=execution_id,
            ))
    return signals
