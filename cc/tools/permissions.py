"""Tool permission system — declarative access control for tool execution.

Provides:
- ToolPermission enum (read/write/execute/network/mcp)
- PermissionPolicy dataclass (allowlist, denylist, require_approval_for)
- ToolPermissionManager Protocol
- StaticPermissionManager (config-driven allow/deny/approve)
- HitlPermissionManager (extends Static with InterruptManager approval)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class ToolPermission(str, Enum):
    """Permission categories for tool operations."""

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    NETWORK = "network"
    MCP = "mcp"


PermissionDecision = Literal["allow", "deny", "approve"]


@dataclass
class PermissionPolicy:
    """Policy for tool access control.

    - allowlist: Only these tools can run (empty = all allowed)
    - denylist: These tools are always blocked
    - require_approval_for: These tools need HITL confirmation before execution
    """

    allowlist: list[str] = field(default_factory=list)
    denylist: list[str] = field(default_factory=list)
    require_approval_for: list[str] = field(default_factory=list)

    def check(self, tool_name: str) -> PermissionDecision:
        """Evaluate policy for a tool name.

        Priority: denylist > require_approval > allowlist > default allow.
        """
        if tool_name in self.denylist:
            return "deny"
        if tool_name in self.require_approval_for:
            return "approve"
        if self.allowlist and tool_name not in self.allowlist:
            return "deny"
        return "allow"


@runtime_checkable
class ToolPermissionManager(Protocol):
    """Interface for tool permission checks."""

    async def check_permission(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> PermissionDecision:
        """Check if tool execution is permitted.

        Returns:
            "allow" — proceed with execution
            "deny" — block execution, return error
            "approve" — needs human confirmation (HITL)
        """
        ...


class StaticPermissionManager:
    """Permission manager driven by static policy configuration.

    Does not perform HITL — "approve" decisions are returned as-is
    for the caller to handle (or use HitlPermissionManager instead).
    """

    def __init__(self, policy: PermissionPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> PermissionPolicy:
        return self._policy

    async def check_permission(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> PermissionDecision:
        """Check permission against static policy."""
        return self._policy.check(tool_name)

    @classmethod
    def from_config(cls, cfg: Any) -> StaticPermissionManager:
        """Build from CCConfig — reads tools_allowlist, tools_denylist, tools_require_approval."""
        allowlist = getattr(cfg, "tools_allowlist", None) or []
        denylist = getattr(cfg, "tools_denylist", None) or []
        require_approval = getattr(cfg, "tools_require_approval", None) or []

        # Parse comma-separated strings from env vars
        if isinstance(allowlist, str):
            allowlist = [t.strip() for t in allowlist.split(",") if t.strip()]
        if isinstance(denylist, str):
            denylist = [t.strip() for t in denylist.split(",") if t.strip()]
        if isinstance(require_approval, str):
            require_approval = [t.strip() for t in require_approval.split(",") if t.strip()]

        policy = PermissionPolicy(
            allowlist=allowlist,
            denylist=denylist,
            require_approval_for=require_approval,
        )
        return cls(policy)


class HitlPermissionManager:
    """Permission manager that uses InterruptManager for approval decisions.

    Wraps StaticPermissionManager and, for tools that require approval,
    triggers a HITL confirmation via the configured InterruptManager.
    """

    def __init__(
        self,
        policy: PermissionPolicy,
        interrupt_manager: Any,  # InterruptManager protocol
    ) -> None:
        self._static = StaticPermissionManager(policy)
        self._interrupt_manager = interrupt_manager

    @property
    def policy(self) -> PermissionPolicy:
        return self._static.policy

    async def check_permission(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> PermissionDecision:
        """Check permission — triggers HITL confirmation for 'approve' decisions."""
        decision = await self._static.check_permission(tool_name, tool_input)

        if decision != "approve":
            return decision

        # Trigger HITL confirmation
        try:
            from cc.hitl.contract import InterruptRequest

            request = InterruptRequest(
                question=f"Tool '{tool_name}' requires approval. Allow execution?",
                choices=["yes", "no"],
                metadata={"tool_name": tool_name, "tool_input": tool_input},
            )
            response = await self._interrupt_manager.request_input(request)

            if response.value.lower() in ("yes", "y", "allow"):
                logger.info("Tool %s approved by user", tool_name)
                return "allow"
            else:
                logger.info("Tool %s denied by user", tool_name)
                return "deny"

        except Exception as e:
            logger.warning("HITL approval failed for %s: %s — defaulting to deny", tool_name, e)
            return "deny"
