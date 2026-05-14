"""Custom ToolNode with concurrency-safe batching and hooks integration."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

from cc.langgraph.state import AgentState

logger = logging.getLogger(__name__)

MAX_CONCURRENCY = 10


class CCToolNode:
    """Custom tool execution node that replaces the built-in ToolNode.

    Preserves the original orchestration logic:
    - Partition tool calls into batches by concurrency safety
    - Execute concurrent batches with semaphore-limited parallelism
    - Execute serial batches one at a time
    - Wrap each execution with PreToolUse/PostToolUse hooks
    - Converge all exceptions into ToolMessage with status="error"
    """

    def __init__(self, tools: list[BaseTool], hooks: list[Any] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self._hooks = hooks

    async def __call__(self, state: AgentState) -> dict:
        """Execute tool calls from the last AIMessage.

        This is the node function that LangGraph will call.
        """
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {"messages": []}

        tool_calls = last_msg.tool_calls

        # Partition into batches
        batches = self._partition_batches(tool_calls)

        tool_messages: list[ToolMessage] = []
        for batch in batches:
            if len(batch) == 1:
                # Serial execution
                msg = await self._execute_one(batch[0])
                tool_messages.append(msg)
            else:
                # Concurrent execution with semaphore
                batch_msgs = await self._execute_batch(batch)
                tool_messages.extend(batch_msgs)

        return {"messages": tool_messages}

    def _partition_batches(self, tool_calls: list[dict]) -> list[list[dict]]:
        """Partition tool calls into concurrent-safe and serial batches.

        Same logic as the original _partition_batches() in orchestration.py:
        - Consecutive concurrency-safe tools are grouped into one batch
        - Non-safe tools are placed in singleton batches
        """
        batches: list[list[dict]] = []
        current_concurrent: list[dict] = []

        for tc in tool_calls:
            tool_name = tc.get("name", "")
            tool = self._tools.get(tool_name)
            tool_input = tc.get("args", {})

            # Check concurrency safety
            is_safe = False
            if tool is not None and hasattr(tool, "is_concurrency_safe"):
                is_safe = tool.is_concurrency_safe(tool_input)

            if is_safe:
                current_concurrent.append(tc)
            else:
                # Flush concurrent batch first
                if current_concurrent:
                    batches.append(current_concurrent)
                    current_concurrent = []
                # Non-safe tool as singleton batch
                batches.append([tc])

        if current_concurrent:
            batches.append(current_concurrent)

        return batches

    async def _execute_one(self, tool_call: dict) -> ToolMessage:
        """Execute a single tool call with hooks integration.

        Flow: PreToolUse hooks -> tool execution -> PostToolUse hooks
        If pre-hooks block, return error ToolMessage.
        If execution fails, return error ToolMessage (never raises).
        """
        tool_call_id = tool_call.get("id", "")
        tool_name = tool_call.get("name", "")
        tool_input = tool_call.get("args", {})

        # PreToolUse hooks
        if self._hooks:
            from cc.hooks.hook_runner import run_pre_tool_hooks
            try:
                hook_result = await run_pre_tool_hooks(self._hooks, tool_name, tool_input)
                if hook_result.blocked:
                    return ToolMessage(
                        content=f"Blocked by hook: {hook_result.message}",
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )
            except Exception as e:
                logger.warning("Pre-tool hook error: %s", e)

        # Execute tool
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolMessage(
                content=f"Error: Unknown tool '{tool_name}'",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        try:
            result = await tool.ainvoke(tool_input)
            content = result if isinstance(result, str) else str(result)
        except Exception as e:
            content = f"Error: {e}"

        # PostToolUse hooks
        if self._hooks:
            from cc.hooks.hook_runner import run_post_tool_hooks
            try:
                await run_post_tool_hooks(self._hooks, tool_name, tool_input, content)
            except Exception as e:
                logger.warning("Post-tool hook error: %s", e)

        # Determine if this was an error
        is_error = content.startswith("Error:") or content.startswith("Blocked by hook:")
        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error" if is_error else "tool",
        )

    async def _execute_batch(self, batch: list[dict]) -> list[ToolMessage]:
        """Execute a batch of tool calls concurrently with semaphore limiting.

        Same pattern as the original run_tools() concurrent branch.
        """
        sem = asyncio.Semaphore(MAX_CONCURRENCY)

        async def _execute_with_sem(tc: dict) -> ToolMessage:
            async with sem:
                return await self._execute_one(tc)

        results = await asyncio.gather(*[_execute_with_sem(tc) for tc in batch])
        return list(results)
