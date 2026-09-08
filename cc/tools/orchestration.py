"""Tool orchestration — concurrent/serial dispatch with hooks integration.

Corresponds to TS: services/tools/toolOrchestration.ts + toolExecution.ts.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from .base import ToolRegistry, ToolResult

if TYPE_CHECKING:
    from cc.hooks.hook_runner import HookConfig
    from cc.models.content_blocks import ToolUseBlock
    from cc.tools.permissions import ToolPermissionManager
    from cc.tools.audit import ToolAuditLogger

logger = logging.getLogger(__name__)

MAX_CONCURRENCY = 10


async def run_tools(
    tool_use_blocks: list[ToolUseBlock],
    registry: ToolRegistry,
    hooks: list[HookConfig] | None = None,
    permission_manager: ToolPermissionManager | None = None,
    audit_logger: ToolAuditLogger | None = None,
) -> list[tuple[str, ToolResult]]:
    """Execute tool calls, respecting concurrency safety and hooks.

    Corresponds to TS: services/tools/toolOrchestration.ts runTools().

    Hooks integration: PreToolUse hooks can block execution, PostToolUse hooks
    are called after each tool completes.
    Permission integration: If permission_manager is set, checks before execution.
    Audit integration: If audit_logger is set, logs every tool execution decision.
    """
    results: list[tuple[str, ToolResult]] = []
    batches = _partition_batches(tool_use_blocks, registry)

    for batch in batches:
        if len(batch) == 1:
            tu = batch[0]
            result = await _execute_one(tu, registry, hooks, permission_manager, audit_logger)
            results.append((tu.id, result))
        else:
            sem = asyncio.Semaphore(MAX_CONCURRENCY)
            batch_results = await asyncio.gather(
                *[_execute_with_sem(sem, b, registry, hooks, permission_manager, audit_logger) for b in batch]
            )
            results.extend(batch_results)

    return results


async def _execute_with_sem(
    sem: asyncio.Semaphore,
    block: ToolUseBlock,
    registry: ToolRegistry,
    hooks: list[HookConfig] | None,
    permission_manager: ToolPermissionManager | None = None,
    audit_logger: ToolAuditLogger | None = None,
) -> tuple[str, ToolResult]:
    """Execute a tool within a semaphore-bounded context."""
    async with sem:
        return (block.id, await _execute_one(block, registry, hooks, permission_manager, audit_logger))


def _partition_batches(
    blocks: list[ToolUseBlock],
    registry: ToolRegistry,
) -> list[list[ToolUseBlock]]:
    """Partition tool use blocks into execution batches."""
    batches: list[list[ToolUseBlock]] = []
    current_concurrent: list[ToolUseBlock] = []

    for block in blocks:
        tool = registry.get(block.name)
        is_safe = tool is not None and tool.is_concurrency_safe(block.input)

        if is_safe:
            current_concurrent.append(block)
        else:
            if current_concurrent:
                batches.append(current_concurrent)
                current_concurrent = []
            batches.append([block])

    if current_concurrent:
        batches.append(current_concurrent)

    return batches


async def _execute_one(
    block: ToolUseBlock,
    registry: ToolRegistry,
    hooks: list[HookConfig] | None,
    permission_manager: ToolPermissionManager | None = None,
    audit_logger: ToolAuditLogger | None = None,
) -> ToolResult:
    """Execute a single tool call with permission check, pre/post hooks, and audit."""
    tool = registry.get(block.name)
    if tool is None:
        return ToolResult(content=f"Error: Unknown tool '{block.name}'", is_error=True)

    # Permission check
    if permission_manager is not None:
        decision = await permission_manager.check_permission(block.name, block.input)
        if decision == "deny":
            if audit_logger:
                audit_logger.log_deny(block.name, block.input, reason="policy")
            return ToolResult(
                content=f"Permission denied: {block.name}",
                is_error=True,
            )
        # "approve" decision means HITL already confirmed (HitlPermissionManager resolves it)
        # If still "approve" here, it means no HITL manager — treat as deny for safety
        if decision == "approve":
            if audit_logger:
                audit_logger.log_deny(block.name, block.input, reason="approval_required_no_hitl")
            return ToolResult(
                content=f"Permission denied: {block.name} requires approval but no HITL manager configured",
                is_error=True,
            )

    # Run PreToolUse hooks
    if hooks:
        from cc.hooks.hook_runner import run_pre_tool_hooks

        hook_result = await run_pre_tool_hooks(hooks, block.name, block.input)
        if hook_result.blocked:
            if audit_logger:
                audit_logger.log_deny(block.name, block.input, reason=f"hook: {hook_result.message}")
            return ToolResult(
                content=f"Blocked by hook: {hook_result.message}",
                is_error=True,
            )

    # Execute tool (with tracing)
    from cc.tracing import trace_span

    start_time = time.time()
    async with trace_span("tool.execute", tool_name=block.name) as span:
        try:
            result = await tool.execute(block.input)
            # Apply result size limit to prevent context window overflow
            from cc.tools.result_limiter import limit_tool_result
            from cc.config import get_config
            _cfg = get_config()
            if not result.is_error:
                result = ToolResult(
                    content=limit_tool_result(
                        result.text,
                        max_chars=_cfg.tool_result_max_chars,
                        mode=_cfg.tool_result_truncation_mode,
                    ),
                    is_error=False,
                )
            span.set_attribute("is_error", result.is_error)
            span.set_attribute("result_len", len(result.text))
        except Exception as e:
            logger.warning("Tool %s failed: %s", block.name, e)
            result = ToolResult(content=f"Error: {e}", is_error=True)
            span.set_attribute("is_error", True)

    duration_ms = (time.time() - start_time) * 1000

    # Audit log
    if audit_logger:
        audit_logger.log_allow(block.name, block.input, duration_ms=duration_ms, is_error=result.is_error)

    # Run PostToolUse hooks
    if hooks:
        from cc.hooks.hook_runner import run_post_tool_hooks

        await run_post_tool_hooks(hooks, block.name, block.input, result.text)

    return result
