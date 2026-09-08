"""Audit trace recorder — captures node execution events."""

from __future__ import annotations

import time
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from cc.audit.trace import AuditEntry, AuditTrace, GuardDecisionRecord

if TYPE_CHECKING:
    from cc.output.schema import FinalOutput

_SNAPSHOT_KEYS = (
    "turn_count",
    "last_error",
    "max_turns",
    "retry_count",
    "messages_len",
    "experience_retrieval",
)


class NullAuditRecorder:
    """Zero-overhead recorder when audit is disabled."""

    async def begin_node(self, node_name: str, state: dict[str, Any]) -> str:
        return ""

    async def end_node(
        self,
        node_name: str,
        state: dict[str, Any],
        token: str = "",
        guard_decisions: list[Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: int = 0,
        token_usage: dict[str, Any] | None = None,
    ) -> None:
        pass

    async def record_node_start(self, node_name: str, state: dict[str, Any]) -> str:
        return await self.begin_node(node_name, state)

    async def record_node_end(
        self,
        node_name: str,
        state: dict[str, Any],
        guard_decisions: list[Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: int = 0,
        token_usage: dict[str, Any] | None = None,
        token: str = "",
    ) -> None:
        await self.end_node(
            node_name, state, token=token,
            guard_decisions=guard_decisions, tool_calls=tool_calls,
            duration_ms=duration_ms, token_usage=token_usage,
        )

    def finalize(
        self,
        final_state: str,
        total_tokens: int = 0,
        final_output: FinalOutput | None = None,
    ) -> AuditTrace | None:
        return None

    def drain_guard_decisions(self) -> list[Any]:
        return []


class AuditTraceRecorder:
    """Records structured audit entries for each graph node execution."""

    def __init__(
        self,
        execution_id: str,
        plan_hash: str = "",
        compiled_graph: str = "default",
        guard_policy: str = "",
    ) -> None:
        self._trace = AuditTrace(
            execution_id=execution_id,
            plan_hash=plan_hash,
            compiled_graph=compiled_graph,
            guard_policy=guard_policy,
            started_at=datetime.now(UTC),
        )
        self._state_before: dict[str, dict[str, Any]] = {}
        self._node_start_times: dict[str, float] = {}
        self._invocation_seq = 0
        self._pending_guard_decisions: list[Any] = []

    @property
    def trace(self) -> AuditTrace:
        return self._trace

    async def begin_node(self, node_name: str, state: dict[str, Any]) -> str:
        """Snapshot state before node execution; return unique invocation token."""
        self._invocation_seq += 1
        token = f"{node_name}#{self._invocation_seq}"
        self._state_before[token] = _snapshot_keys(state)
        self._node_start_times[token] = time.perf_counter()
        return token

    async def end_node(
        self,
        node_name: str,
        state: dict[str, Any],
        token: str = "",
        guard_decisions: list[Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: int = 0,
        token_usage: dict[str, Any] | None = None,
    ) -> None:
        """Record node completion with state diff and guard decisions."""
        if not token:
            token = f"{node_name}#{self._invocation_seq}"
        before = self._state_before.pop(token, {})
        after = _snapshot_keys(state)
        start = self._node_start_times.pop(token, None)
        if not duration_ms and start is not None:
            duration_ms = int((time.perf_counter() - start) * 1000)

        decisions = list(guard_decisions or []) + self._pending_guard_decisions
        self._pending_guard_decisions.clear()

        guard_records = _to_guard_records(decisions)
        guard_records.extend(_sandbox_guard_records(tool_calls or []))
        entry = AuditEntry(
            node=node_name,
            timestamp=datetime.now(UTC),
            duration_ms=duration_ms,
            guard_decisions=guard_records,
            state_delta=_diff_state(before, after),
            tool_calls=tool_calls or [],
            token_usage=token_usage or {},
        )
        self._trace.entries.append(entry)

        if any(g.result == "deny" for g in guard_records):
            self._trace.guard_violations.append(entry)

    async def record_node_start(self, node_name: str, state: dict[str, Any]) -> str:
        return await self.begin_node(node_name, state)

    async def record_node_end(
        self,
        node_name: str,
        state: dict[str, Any],
        guard_decisions: list[Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: int = 0,
        token_usage: dict[str, Any] | None = None,
        token: str = "",
    ) -> None:
        await self.end_node(
            node_name, state, token=token,
            guard_decisions=guard_decisions, tool_calls=tool_calls,
            duration_ms=duration_ms, token_usage=token_usage,
        )

    def record_guard_decision(self, decision: Any) -> None:
        """Queue a guard decision for the next end_node on the tools node."""
        self._pending_guard_decisions.append(decision)

    def drain_guard_decisions(self) -> list[Any]:
        """Return and clear pending guard decisions."""
        decisions = list(self._pending_guard_decisions)
        self._pending_guard_decisions.clear()
        return decisions

    def finalize(
        self,
        final_state: str,
        total_tokens: int = 0,
        final_output: FinalOutput | None = None,
    ) -> AuditTrace:
        """Mark trace complete and return it."""
        self._trace.final_state = final_state
        self._trace.total_tokens = total_tokens
        if final_output is not None:
            self._trace.final_output = final_output
        self._trace.finished_at = datetime.now(UTC)
        return self._trace


def _snapshot_keys(state: dict[str, Any]) -> dict[str, Any]:
    """Extract lightweight state snapshot for diffing."""
    snap: dict[str, Any] = {}
    messages = state.get("messages", [])
    snap["messages_len"] = len(messages) if messages else 0
    for key in _SNAPSHOT_KEYS:
        if key in state:
            snap[key] = state[key]
    return snap


def _diff_state(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute changed fields between two snapshots."""
    delta: dict[str, Any] = {}
    all_keys = set(before) | set(after)
    for key in all_keys:
        if before.get(key) != after.get(key):
            delta[key] = {"before": before.get(key), "after": after.get(key)}
    return delta


def _to_guard_records(guard_decisions: list[Any] | None) -> list[GuardDecisionRecord]:
    """Convert GuardDecision objects or dicts to GuardDecisionRecord."""
    if not guard_decisions:
        return []
    records: list[GuardDecisionRecord] = []
    for item in guard_decisions:
        if hasattr(item, "decision"):
            result = "deny" if item.denied else ("approve" if item.needs_approval else "pass")
            detail = "; ".join(getattr(item, "reasons", []) or [])
            records.append(GuardDecisionRecord(
                rule=f"guard:{getattr(item, 'policy', '')}",
                result=result,
                detail=detail,
            ))
        elif isinstance(item, dict):
            records.append(GuardDecisionRecord(
                rule=item.get("rule", "guard"),
                result=item.get("result", "pass"),
                detail=item.get("detail", ""),
            ))
        elif isinstance(item, GuardDecisionRecord):
            records.append(item)
    return records


def _sandbox_guard_records(tool_calls: list[dict[str, Any]]) -> list[GuardDecisionRecord]:
    """Convert denied sandbox decisions into audit violation records."""
    records: list[GuardDecisionRecord] = []
    for call in tool_calls:
        sandbox = call.get("sandbox")
        if not isinstance(sandbox, dict):
            continue
        if sandbox.get("allowed") is not False:
            continue
        backend = str(sandbox.get("backend") or "unknown")
        reason = str(sandbox.get("reason") or "sandbox denied tool execution")
        records.append(GuardDecisionRecord(
            rule=f"bash:sandbox:{backend}",
            result="deny",
            detail=reason,
        ))
    return records


_default_recorder = NullAuditRecorder()
_recorder_var: ContextVar[AuditTraceRecorder | NullAuditRecorder] = ContextVar(
    "cc_audit_recorder",
    default=_default_recorder,
)


def get_audit_recorder() -> AuditTraceRecorder | NullAuditRecorder:
    """Return the recorder bound to the current async execution context."""
    return _recorder_var.get()


def set_audit_recorder(recorder: AuditTraceRecorder | NullAuditRecorder) -> None:
    """Bind an audit recorder to the current async execution context."""
    _recorder_var.set(recorder)


def create_audit_recorder(cfg: Any, execution_id: str, **kwargs: Any) -> AuditTraceRecorder | NullAuditRecorder:
    """Create recorder from config; returns NullAuditRecorder when disabled."""
    if not getattr(cfg, "audit_enabled", True):
        return NullAuditRecorder()
    return AuditTraceRecorder(execution_id=execution_id, **kwargs)
