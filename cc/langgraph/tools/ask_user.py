"""AskUserQuestionTool — LangChain BaseTool migration with interrupt pattern."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from cc.hitl import InterruptRequest, build_interrupt_payload
from cc.langgraph.tools_base import CCBaseTool


class AskUserInput(BaseModel):
    question: str = Field(description="The question to ask the user")


class AskUserQuestionTool(CCBaseTool):
    """Ask the user a question and wait for their response.

    In the LangGraph architecture, this uses the interrupt() pattern
    for human-in-the-loop, rather than blocking stdin.
    """

    name: str = "AskUserQuestion"
    description: str = "Ask the user a question and wait for their response."
    args_schema: type[AskUserInput] = AskUserInput

    input_fn: Any = None  # Injected by REPL for non-LangGraph fallback

    def _run(self, question: str) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, question: str) -> str:
        if not question:
            return "Error: question is required"

        # Try LangGraph interrupt pattern first
        try:
            from langgraph.types import interrupt
            # This will pause the graph execution and return control to the REPL
            answer = interrupt(build_interrupt_payload(InterruptRequest(question=question)))
            return answer
        except Exception:
            pass

        # Fallback to blocking stdin input (for non-LangGraph usage)
        if self.input_fn is not None:
            try:
                return self.input_fn(question)
            except (EOFError, KeyboardInterrupt):
                return "(User did not answer)"

        return "(Cannot ask user in non-interactive mode)"
