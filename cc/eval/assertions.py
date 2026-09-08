"""Assertion types and checking logic for eval scenarios.

Re-exports from the monolithic eval_framework module.
"""

from cc.eval_framework import Assertion, AssertionResult, EvalContext, check_assertion

__all__ = ["Assertion", "AssertionResult", "EvalContext", "check_assertion"]
