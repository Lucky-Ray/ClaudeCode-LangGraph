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
    """Custom tool execution node with caching support.

    Preserves the original orchestration logic:
    - Partition tool calls into batches by concurrency safety
    - Execute concurrent batches with semaphore-limited parallelism
    - Execute serial batches one at a time
    - Wrap each execution with PreToolUse/PostToolUse hooks
    - Converge all exceptions into ToolMessage with status="error"

    New: Tool result caching (Batch 42)
    - Check ToolResultCache before executing read-only tools
    - Cache result after successful execution
    - Invalidate cache after FileWrite/FileEdit
    """

    def __init__(
        self,
        tools: list[BaseTool],
        hooks: list[Any] | None = None,
        tool_cache: Any | None = None,
        guard_policy: Any | None = None,
        interrupt_manager: Any | None = None,
    ) -> None:
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self._hooks = hooks
        self._tool_cache = tool_cache  # ToolResultCache instance
        self._guard_policy = guard_policy
        self._interrupt_manager = interrupt_manager

    async def __call__(self, state: AgentState) -> dict:
        """Execute tool calls from the last AIMessage."""
        from cc.audit.recorder import AuditTraceRecorder, NullAuditRecorder, get_audit_recorder

        recorder = get_audit_recorder()
        audit_token = ""
        if not isinstance(recorder, NullAuditRecorder):
            audit_token = await recorder.begin_node("tools", dict(state))

        messages = state.get("messages", [])
        if not messages:
            result = {"messages": []}
            if audit_token:
                after = dict(state)
                after.update(result)
                await recorder.end_node("tools", after, token=audit_token)
            return result

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            result = {"messages": []}
            if audit_token:
                after = dict(state)
                after.update(result)
                await recorder.end_node("tools", after, token=audit_token)
            return result

        tool_calls = last_msg.tool_calls
        guard_decisions: list[Any] = []
        tool_call_records: list[dict[str, Any]] = []

        # Partition into batches
        batches = self._partition_batches(tool_calls)

        tool_messages: list[ToolMessage] = []
        for batch in batches:
            if len(batch) == 1:
                msg = await self._execute_one(batch[0], guard_decisions, tool_call_records)
                tool_messages.append(msg)
            else:
                batch_msgs = await self._execute_batch(batch, guard_decisions, tool_call_records)
                tool_messages.extend(batch_msgs)

        result = {"messages": tool_messages}
        if audit_token and not isinstance(recorder, NullAuditRecorder):
            after = dict(state)
            after.update(result)
            await recorder.end_node(
                "tools", after, token=audit_token,
                guard_decisions=guard_decisions,
                tool_calls=tool_call_records,
            )
        return result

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

    async def _execute_one(
        self,
        tool_call: dict,
        guard_decisions: list[Any] | None = None,
        tool_call_records: list[dict[str, Any]] | None = None,
    ) -> ToolMessage:
        """Execute a single tool call with hooks integration.

        Flow: PreToolUse hooks -> tool execution -> PostToolUse hooks
        If pre-hooks block, return error ToolMessage.
        If execution fails, return error ToolMessage (never raises).
        """
        tool_call_id = tool_call.get("id", "")
        tool_name = tool_call.get("name", "")
        tool_input = tool_call.get("args", {})

        # Guard policy evaluation (before hooks)
        if self._guard_policy:
            decision = self._guard_policy.evaluate(tool_name, tool_input)
            if guard_decisions is not None:
                guard_decisions.append(decision)
            from cc.audit.recorder import AuditTraceRecorder, get_audit_recorder
            recorder = get_audit_recorder()
            if isinstance(recorder, AuditTraceRecorder):
                recorder.record_guard_decision(decision)
            if decision.denied:
                return ToolMessage(
                    content=f"Guard denied: {'; '.join(decision.reasons)}",
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    status="error",
                )
            if decision.needs_approval:
                approved = await self._request_guard_approval(tool_name, tool_input, decision.reasons)
                if not approved:
                    return ToolMessage(
                        content=f"Guard approval denied: {'; '.join(decision.reasons)}",
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )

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

        # Tool result cache check (Batch 42)
        cached_result = self._check_cache(tool_name, tool_input)
        if cached_result is not None:
            logger.debug("Tool cache hit: %s", tool_name)
            return ToolMessage(
                content=cached_result,
                tool_call_id=tool_call_id,
                name=tool_name,
                status="success",
            )

        # Execute tool
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolMessage(
                content=f"Error: Unknown tool '{tool_name}'",
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        metadata: dict[str, Any] = {}
        try:
            from cc.tracing.span import trace_span

            async with trace_span(
                "tool.execute",
                tool_name=tool_name,
                tool_call_id=tool_call_id,
            ) as span:
                if callable(getattr(type(tool), "ainvoke_with_metadata", None)):
                    payload = await tool.ainvoke_with_metadata(tool_input)  # type: ignore[attr-defined]
                    content = str(payload.get("content", ""))
                    metadata = dict(payload.get("metadata", {}) or {})
                else:
                    result = await tool.ainvoke(tool_input)
                    content = result if isinstance(result, str) else str(result)

                sandbox = metadata.get("sandbox")
                if isinstance(sandbox, dict):
                    span.set_attribute("bash.sandbox.backend", sandbox.get("backend", ""))
                    span.set_attribute("bash.sandbox.allowed", bool(sandbox.get("allowed")))
                    span.set_attribute("bash.sandbox.timeout_ms", sandbox.get("timeout_ms", 0))
                    if sandbox.get("reason"):
                        span.set_attribute("bash.sandbox.reason", sandbox["reason"])
                security_risk = metadata.get("security_risk")
                if security_risk:
                    span.set_attribute("bash.security_risk", str(security_risk))
                artifact = metadata.get("artifact")
                if isinstance(artifact, dict):
                    span.set_attribute("tool.artifact.uri", artifact.get("uri", ""))
                    span.set_attribute("tool.artifact.size_bytes", artifact.get("size_bytes", 0))
        except Exception as e:
            content = f"Error: {e}"

        if not content.startswith("Error:") and "artifact" not in metadata:
            content = self._externalize_large_result(tool_name, content, metadata)

        # Cache successful result (Batch 42)
        if not content.startswith("Error:") and not content.startswith("Blocked by hook:"):
            self._store_cache(tool_name, tool_input, content)

        # Invalidate cache for write tools (FileWrite/FileEdit)
        if tool_name in ("FileWrite", "FileEdit", "file_write", "file_edit"):
            path = tool_input.get("file_path", tool_input.get("path", ""))
            if path:
                self._invalidate_cache(path)

        # PostToolUse hooks
        if self._hooks:
            from cc.hooks.hook_runner import run_post_tool_hooks
            try:
                await run_post_tool_hooks(self._hooks, tool_name, tool_input, content)
            except Exception as e:
                logger.warning("Post-tool hook error: %s", e)

        # Determine if this was an error
        is_error = (
            bool(metadata.get("is_error"))
            or content.startswith("Error:")
            or content.startswith("Blocked by hook:")
        )
        if tool_call_records is not None:
            record = {
                "name": tool_name,
                "input": tool_input,
                "error": is_error or content.startswith("Guard denied") or content.startswith("Guard approval denied"),
            }
            if "sandbox" in metadata:
                record["sandbox"] = metadata["sandbox"]
            if "security_risk" in metadata:
                record["security_risk"] = metadata["security_risk"]
            if "artifact" in metadata:
                record["artifact"] = metadata["artifact"]
            if "rag" in metadata:
                record["rag"] = metadata["rag"]
            tool_call_records.append(record)
        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error" if is_error else "success",
        )

    async def _execute_batch(
        self,
        batch: list[dict],
        guard_decisions: list[Any] | None = None,
        tool_call_records: list[dict[str, Any]] | None = None,
    ) -> list[ToolMessage]:
        """Execute a batch of tool calls concurrently with semaphore limiting."""
        sem = asyncio.Semaphore(MAX_CONCURRENCY)

        async def _execute_with_sem(tc: dict) -> ToolMessage:
            async with sem:
                return await self._execute_one(tc, guard_decisions, tool_call_records)

        results = await asyncio.gather(*[_execute_with_sem(tc) for tc in batch])
        return list(results)

    async def _request_guard_approval(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        reasons: list[str],
    ) -> bool:
        """Request HITL approval for guard policy; deny in non-interactive mode."""
        if not self._interrupt_manager:
            return False
        from cc.hitl.contract import InterruptRequest

        request = InterruptRequest(
            question=(
                f"Guard policy requires approval for '{tool_name}': "
                f"{'; '.join(reasons)}. Allow execution?"
            ),
            choices=["yes", "no"],
            metadata={"tool_name": tool_name, "tool_input": tool_input, "guard_reasons": reasons},
        )
        try:
            response = await self._interrupt_manager.request_input(request)
            return response.value.lower() in ("yes", "y", "allow")
        except Exception as e:
            logger.warning("Guard approval failed for %s: %s — defaulting to deny", tool_name, e)
            return False

    def _check_cache(self, tool_name: str, tool_input: dict) -> str | None:
        """Check tool result cache for a cached result."""
        if self._tool_cache is None or not self._tool_cache.available:
            return None

        # Only cache deterministic read-only tools
        if not self._is_cacheable_tool(tool_name, tool_input):
            return None

        try:
            return self._tool_cache.get(tool_name, tool_input)
        except Exception:
            return None

    def _store_cache(self, tool_name: str, tool_input: dict, result: str) -> None:
        """Store tool result in cache (if cacheable)."""
        if self._tool_cache is None or not self._tool_cache.available:
            return

        if not self._is_cacheable_tool(tool_name, tool_input):
            return

        try:
            self._tool_cache.set(tool_name, tool_input, result)
        except Exception:
            pass

    def _invalidate_cache(self, path: str) -> None:
        """Invalidate cached results related to a modified file path."""
        if self._tool_cache is None or not self._tool_cache.available:
            return

        try:
            self._tool_cache.invalidate_path(path)
        except Exception:
            pass

    def _is_cacheable_tool(self, tool_name: str, tool_input: dict) -> bool:
        """Check whether a tool call is safe to cache.

        Only deterministic, read-only tools are cacheable:
        - Grep, Glob, FileRead: always cacheable
        - Bash: only when is_readonly_command(cmd) returns True
        - All write tools: never cacheable
        """
        # Never cache write tools
        if tool_name in ("FileWrite", "FileEdit", "file_write", "file_edit",
                         "Bash_bash_command_write"):
            return False

        # Always cache read-only file tools
        if tool_name in ("Grep", "Glob", "FileRead", "grep", "glob", "file_read"):
            return True

        # Bash: check if command is read-only
        if tool_name in ("Bash", "bash"):
            cmd = tool_input.get("command", "")
            from cc.cache.bash_safety import is_readonly_command
            return is_readonly_command(cmd)

        return False

    def _externalize_large_result(
        self,
        tool_name: str,
        content: str,
        metadata: dict[str, Any],
    ) -> str:
        """Store oversized tool output as an artifact and return a compact pointer."""
        try:
            from cc.config import get_config
            from cc.tools.artifacts import write_text_artifact

            cfg = get_config()
            size_bytes = len(content.encode("utf-8", errors="replace"))
            if size_bytes <= cfg.tool_artifact_threshold_bytes:
                return content
            artifact = write_text_artifact(
                content,
                store_dir=cfg.tool_artifact_dir,
                label=tool_name.lower(),
            )
            metadata["artifact"] = artifact.to_dict()
            from cc.tools.artifacts import persist_and_summarize_message

            preview_len = max(cfg.tool_artifact_threshold_bytes // 4, 1)
            from cc.tools.artifacts import _middle_out_preview
            preview = _middle_out_preview(content, preview_len)
            return persist_and_summarize_message(
                preview=preview,
                artifact=artifact,
                total_chars=len(content),
            )
        except Exception as exc:
            logger.warning("Failed to externalize tool result: %s", exc)
            return content
