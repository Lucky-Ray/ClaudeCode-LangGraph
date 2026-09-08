"""CC Eval Framework package — repeatable agent behavior testing.

This package re-exports from cc.eval_framework for backward compatibility.
The single-file module remains the source of truth; this package provides
a cleaner import path: ``from cc.eval import EvalRunner, EvalScenario``.
"""

from cc.eval_framework import (
    Assertion,
    AssertionResult,
    EvalContext,
    EvalResult,
    EvalRunner,
    EvalScenario,
    MockToolRegistry,
    MockToolResult,
    ScriptedLLMClient,
    ScriptedResponse,
    ToolMockSpec,
    Turn,
    check_assertion,
    run_eval_cli,
)

__all__ = [
    "Assertion",
    "AssertionResult",
    "EvalContext",
    "EvalResult",
    "EvalRunner",
    "EvalScenario",
    "MockToolRegistry",
    "MockToolResult",
    "ScriptedLLMClient",
    "ScriptedResponse",
    "ToolMockSpec",
    "Turn",
    "check_assertion",
    "run_eval_cli",
]
