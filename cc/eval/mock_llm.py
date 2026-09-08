"""Scripted LLM client for eval scenarios.

Re-exports from the monolithic eval_framework module.
"""

from cc.eval_framework import ScriptedLLMClient, ScriptedResponse

__all__ = ["ScriptedLLMClient", "ScriptedResponse"]
