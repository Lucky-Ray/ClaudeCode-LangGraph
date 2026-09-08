"""Audit trace JSONL storage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from cc.audit.trace import AuditTrace


class AuditTraceStorage:
    """Append-only JSONL storage for audit traces."""

    def __init__(self, base_dir: str = "~/.cc/audit_traces") -> None:
        self._base_dir = Path(base_dir).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _trace_path(self, date: str) -> Path:
        return self._base_dir / f"{date}.jsonl"

    def _iter_lines(self, file_path: Path) -> Iterator[str]:
        """Stream lines from a JSONL file without loading entire file."""
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    async def save(self, trace: AuditTrace) -> None:
        """Append trace as one JSONL line."""
        started = trace.started_at or datetime.now(UTC)
        date = started.strftime("%Y-%m-%d")
        path = self._trace_path(date)
        line = trace.to_json() + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)

    async def list_traces(
        self,
        date: str | None = None,
        policy: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditTrace]:
        """List traces with optional date/policy filters (streaming, early stop)."""
        traces: list[AuditTrace] = []
        files = sorted(self._base_dir.glob("*.jsonl"), reverse=True)
        if date:
            target = self._trace_path(date)
            files = [target] if target.is_file() else []

        need = offset + limit
        for file_path in files:
            if not file_path.is_file():
                continue
            for line in self._iter_lines(file_path):
                try:
                    trace = AuditTrace.from_json(line)
                except (json.JSONDecodeError, KeyError):
                    continue
                if policy and trace.guard_policy != policy:
                    continue
                traces.append(trace)
                if len(traces) >= need:
                    break
            if len(traces) >= need:
                break

        traces.sort(key=lambda t: t.started_at or datetime.min.replace(tzinfo=UTC), reverse=True)
        return traces[offset : offset + limit]

    async def get_trace(self, execution_id: str) -> AuditTrace | None:
        """Find a trace by execution_id (streaming scan, stops on first match)."""
        for file_path in sorted(self._base_dir.glob("*.jsonl"), reverse=True):
            if not file_path.is_file():
                continue
            for line in self._iter_lines(file_path):
                try:
                    trace = AuditTrace.from_json(line)
                except (json.JSONDecodeError, KeyError):
                    continue
                if trace.execution_id == execution_id:
                    return trace
        return None

    async def get_stats(self) -> dict[str, Any]:
        """Aggregate guard violation statistics from recent traces."""
        by_policy: dict[str, int] = {}
        by_rule: dict[str, int] = {}
        by_tool: dict[str, int] = {}
        by_sandbox_backend: dict[str, int] = {}
        total_violations = 0

        traces = await self.list_traces(limit=1000)
        for trace in traces:
            for entry in trace.entries:
                for tc in entry.tool_calls:
                    sandbox = tc.get("sandbox")
                    if isinstance(sandbox, dict):
                        backend = str(sandbox.get("backend") or "unknown")
                        by_sandbox_backend[backend] = by_sandbox_backend.get(backend, 0) + 1
            for entry in trace.guard_violations:
                total_violations += 1
                if trace.guard_policy:
                    by_policy[trace.guard_policy] = by_policy.get(trace.guard_policy, 0) + 1
                for gd in entry.guard_decisions:
                    if gd.result == "deny":
                        by_rule[gd.rule] = by_rule.get(gd.rule, 0) + 1
                for tc in entry.tool_calls:
                    name = tc.get("name", "unknown")
                    by_tool[name] = by_tool.get(name, 0) + 1

        return {
            "total_violations": total_violations,
            "by_policy": by_policy,
            "by_rule": by_rule,
            "by_tool": by_tool,
            "by_sandbox_backend": by_sandbox_backend,
        }
