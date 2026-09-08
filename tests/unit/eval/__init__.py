"""Tests for cc.eval package import (re-export from eval_framework)."""

from __future__ import annotations


class TestEvalPackageImports:
    def test_import_from_package(self) -> None:
        from cc.eval import EvalRunner, EvalScenario, MockToolRegistry, ScriptedLLMClient
        assert EvalRunner is not None
        assert EvalScenario is not None
        assert MockToolRegistry is not None
        assert ScriptedLLMClient is not None

    def test_import_from_submodules(self) -> None:
        from cc.eval.schema import EvalScenario, Turn, Assertion
        from cc.eval.mock_tools import MockToolRegistry
        from cc.eval.mock_llm import ScriptedLLMClient
        from cc.eval.assertions import check_assertion, EvalContext
        from cc.eval.runner import EvalRunner, run_eval_cli
        assert all([EvalScenario, Turn, Assertion, MockToolRegistry,
                    ScriptedLLMClient, check_assertion, EvalContext,
                    EvalRunner, run_eval_cli])
