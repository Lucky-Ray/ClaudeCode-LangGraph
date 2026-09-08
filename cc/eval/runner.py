"""Eval runner — executes scenarios and produces results.

Re-exports from the monolithic eval_framework module.
"""

from cc.eval_framework import EvalResult, EvalRunner, run_eval_cli

__all__ = ["EvalResult", "EvalRunner", "run_eval_cli"]
