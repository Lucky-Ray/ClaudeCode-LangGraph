"""A2ADelegateTool — delegate tasks to remote agents via A2A protocol.

Wraps A2AClient as a CCBaseTool so the LLM can autonomously decide
to delegate subtasks to specialized remote agents.

Only registered when A2A is enabled (CC_A2A_ENABLED=1 or known agents configured).
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool
from cc.transport.a2a_client import A2AClient, AgentCard

logger = logging.getLogger(__name__)


class A2ADelegateInput(BaseModel):
    agent_url: str = Field(
        description="Base URL of the remote agent (e.g. 'http://review-agent:8001')",
    )
    task_description: str = Field(
        description="What you want the remote agent to do — a clear, self-contained task prompt",
    )
    mode: str = Field(
        default="sync",
        description="Execution mode: 'sync' (wait for full response) or 'stream' (receive incremental updates)",
    )


class A2ADelegateTool(CCBaseTool):
    """Delegate a subtask to a remote agent via the A2A protocol.

    The tool discovers the remote agent's capabilities via its Agent Card,
    then sends the task and returns the response. This enables multi-agent
    collaboration where different agents specialize in different tasks.

    Known agents are configured via CC_A2A_AGENTS env var or a2a_known_agents in config.
    """

    name: str = "a2a_delegate"
    description: str = (
        "Delegate a task to a remote agent via A2A protocol. "
        "Use this when you encounter a task that a specialized agent can handle better. "
        "Provide the agent URL and a clear task description. "
        "The remote agent will process the task and return its result."
    )
    args_schema: type[A2ADelegateInput] = A2ADelegateInput

    known_agents: dict[str, str] = {}  # name → URL mapping, injected at registration

    def _run(self, agent_url: str, task_description: str, mode: str = "sync") -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, agent_url: str, task_description: str, mode: str = "sync") -> str:
        if not agent_url:
            return "Error: agent_url is required"
        if not task_description:
            return "Error: task_description is required"

        # Resolve friendly name → URL if known
        resolved_url = self.known_agents.get(agent_url, agent_url)

        client = A2AClient()

        try:
            # Step 1: Discover the agent's capabilities
            try:
                card_raw = await client.discover(resolved_url)
                card = AgentCard(card_raw)
                logger.info(
                    "A2A delegate: discovered %s (tools: %s)",
                    card.name,
                    ", ".join(card.tools[:5]),
                )
            except Exception as e:
                logger.warning("A2A discover failed, proceeding anyway: %s", e)
                # Discovery failure is non-blocking — the task endpoint may still work

            # Step 2: Send the task
            result = await client.delegate(resolved_url, task_description, mode=mode)
            return result

        except Exception as e:
            logger.warning("A2A delegate failed: %s", e)
            return f"A2A delegation error: {e}"

        finally:
            await client.close()

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        """A2A delegation is safe to run concurrently — remote agents are independent."""
        return True

    def build_dynamic_description(self) -> str:
        """Build a description that includes known agent names for LLM guidance.

        When known_agents is populated, the description lists available agents
        so the LLM knows which specializations it can delegate to.
        """
        base = (
            "Delegate a task to a remote agent via A2A protocol. "
            "Use this when you encounter a task that a specialized agent can handle better. "
            "Provide the agent URL or name and a clear task description. "
            "The remote agent will process the task and return its result."
        )

        if not self.known_agents:
            return base

        agents_list = []
        for name, url in self.known_agents.items():
            agents_list.append(f"  - {name} ({url})")

        agents_str = "\n".join(agents_list)
        return (
            base
            + "\n\nKnown agents you can delegate to (use name or URL as agent_url):\n"
            + agents_str
        )