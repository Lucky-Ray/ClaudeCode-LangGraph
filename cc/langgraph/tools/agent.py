"""AgentTool — LangChain BaseTool migration with nested StateGraph."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool

logger = logging.getLogger(__name__)


class AgentToolInput(BaseModel):
    prompt: str = Field(description="The task for the agent to perform")
    description: str | None = Field(default=None, description="A short description of what the agent will do")
    model: str | None = Field(default=None, description="Optional model override for this agent")


class AgentTool(CCBaseTool):
    """Spawn a sub-agent to handle complex tasks.

    In the LangGraph architecture, this spawns a nested StateGraph
    (sub-agent) rather than calling query_loop directly.
    """

    name: str = "Agent"
    description: str = "Launch a sub-agent to handle complex, multi-step tasks autonomously."
    args_schema: type[AgentToolInput] = AgentToolInput

    parent_tools: list[Any] = []
    call_model_factory: Any = None
    model: str = "claude-sonnet-4-20250514"

    def _run(self, prompt: str, description: str | None = None, model: str | None = None) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, prompt: str, description: str | None = None, model: str | None = None) -> str:
        agent_model = model or self.model

        if not prompt:
            return "Error: prompt is required"

        # Build child tools — inherit parent tools but exclude AgentTool to prevent recursion
        child_tools = [t for t in self.parent_tools if t.name != "Agent"]

        try:
            from cc.compiler.compiler import PlanCompiler
            from cc.compiler.plan import Plan
            from cc.compiler.templates.registry import build_default_registry
            from cc.langgraph.state import AgentState
            from cc.langgraph.chat_model import create_chat_model
            from cc.prompts.sections import DEFAULT_AGENT_PROMPT
            from langchain_core.messages import HumanMessage

            registry = build_default_registry()
            compiler = PlanCompiler(registry)
            default_plan = Plan(workflow="default", params={"tools": child_tools})
            compiled = compiler.compile(default_plan, guard_policy=None)
            sub_graph = compiled.graph

            # Invoke sub-agent
            result = await sub_graph.ainvoke(
                {
                    "messages": [HumanMessage(content=prompt)],
                    "system_prompt": DEFAULT_AGENT_PROMPT,
                    "max_turns": 30,
                    "turn_count": 0,
                    "current_max_tokens": 16384,
                    "max_output_recovery_count": 0,
                    "has_attempted_reactive_compact": False,
                    "compact_consecutive_failures": 0,
                    "retry_count": 0,
                    "last_error": None,
                    "context_window": 200_000,
                    "compact_boundaries": [],
                },
                config={"configurable": {"chat_model": self.call_model_factory(model=agent_model) if self.call_model_factory else None}},
            )

            # Extract text from final messages
            messages = result.get("messages", [])
            output_parts = []
            for msg in messages:
                if hasattr(msg, "content") and isinstance(msg.content, str) and msg.content:
                    output_parts.append(msg.content)

            result_text = "\n".join(output_parts)
            if not result_text.strip():
                return "(Agent produced no output)"

            return result_text

        except Exception as e:
            logger.warning("Agent failed: %s", e)
            return f"Agent error: {e}"
