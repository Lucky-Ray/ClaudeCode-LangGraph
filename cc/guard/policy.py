"""Declarative guard policy — scope, tool, and resource rules."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TOOL_NAME_ALIASES: dict[str, str] = {
    "bash": "bash",
    "filewrite": "file_write",
    "fileedit": "file_edit",
    "fileread": "file_read",
    "grep": "grep",
    "glob": "glob",
}


def _normalize_tool_name(tool_name: str) -> str:
    """Map LangChain tool names to guard policy keys."""
    key = tool_name.replace("_", "").lower()
    return _TOOL_NAME_ALIASES.get(key, tool_name.lower())


_REGEX_MARKERS = (".*", "|", "^", "$", "+", "?", "(", ")", "[", "\\")


def _looks_like_regex(pattern: str) -> bool:
    """Heuristic: pattern contains regex metacharacters beyond glob."""
    return any(marker in pattern for marker in _REGEX_MARKERS)


def _pattern_match(pattern: str, target: str) -> bool:
    """Match using one strategy: wildcard > regex > glob > substring."""
    if pattern == "*":
        return True
    if _looks_like_regex(pattern):
        try:
            return bool(re.search(pattern, target))
        except re.error:
            return False
    if "*" in pattern or "?" in pattern:
        return fnmatch(target, pattern)
    return pattern in target


def _check_approval_condition(cond: dict[str, Any], tool_input: dict[str, Any]) -> bool:
    """Check whether require_approval_if conditions are met."""
    for pat in cond.get("path_pattern", []) or []:
        target = tool_input.get("path", "") or tool_input.get("file_path", "")
        if target and _pattern_match(pat, target):
            return True
    lc = cond.get("lines_changed")
    if lc and isinstance(lc, str) and lc.startswith(">"):
        threshold = int(lc[1:])
        actual = tool_input.get("lines_changed", 0)
        if isinstance(actual, int) and actual > threshold:
            return True
    return False


@dataclass
class ScopeRule:
    """Path scope restrictions using fnmatch globs."""

    allow_paths: list[str] = field(default_factory=list)
    deny_paths: list[str] = field(default_factory=list)

    def check(self, path: str) -> tuple[bool, str | None]:
        """Return (allowed, deny_reason). Deny takes priority over allow."""
        for pat in self.deny_paths:
            if _pattern_match(pat, path):
                return False, f"denied by scope: path matches deny pattern '{pat}'"
        if self.allow_paths:
            for pat in self.allow_paths:
                if _pattern_match(pat, path):
                    return True, None
            return False, "denied by scope: path not in allow list"
        return True, None


@dataclass
class ToolGuardRule:
    """Per-tool allow/deny/approve rules."""

    deny_patterns: list[str] = field(default_factory=list)
    allow_patterns: list[str] = field(default_factory=list)
    require_approval_if: dict[str, Any] = field(default_factory=dict)

    def check(self, tool_input: dict[str, Any]) -> tuple[str, str | None]:
        """Return (allow/deny/approve, reason)."""
        target = (
            tool_input.get("command", "")
            or tool_input.get("path", "")
            or tool_input.get("file_path", "")
            or str(tool_input)
        )
        # Allow-list mode: only explicitly allowed commands pass
        if self.allow_patterns:
            if any(_pattern_match(pat, target) for pat in self.allow_patterns):
                if self.require_approval_if and _check_approval_condition(self.require_approval_if, tool_input):
                    return "approve", "requires approval per guard policy"
                return "allow", None
            return "deny", "denied by tool guard: not in allow list"
        for pat in self.deny_patterns:
            if _pattern_match(pat, target):
                return "deny", f"denied by tool guard: matches pattern '{pat}'"
        if self.require_approval_if and _check_approval_condition(self.require_approval_if, tool_input):
            return "approve", "requires approval per guard policy"
        return "allow", None


@dataclass
class ResourceGuardRule:
    """Resource limits (enforced at plan/runtime level)."""

    max_tokens_per_execution: int | None = None
    max_turns: int | None = None
    max_file_writes: int | None = None


@dataclass
class GuardDecision:
    """Result of a guard policy evaluation."""

    decision: str
    reasons: list[str]
    policy: str

    @property
    def denied(self) -> bool:
        return self.decision == "deny"

    @property
    def needs_approval(self) -> bool:
        return self.decision == "approve"


@dataclass
class GuardPolicy:
    """Declarative security policy loaded from YAML."""

    name: str
    description: str = ""
    scope: ScopeRule = field(default_factory=ScopeRule)
    tool_guards: dict[str, ToolGuardRule] = field(default_factory=dict)
    resource_guards: ResourceGuardRule = field(default_factory=ResourceGuardRule)

    def evaluate(self, tool_name: str, tool_input: dict[str, Any]) -> GuardDecision:
        """Evaluate scope + tool guard rules for a tool call."""
        reasons: list[str] = []
        decision = "allow"
        normalized = _normalize_tool_name(tool_name)

        target_path = tool_input.get("path", "") or tool_input.get("file_path", "") or tool_input.get("cwd", "")
        if target_path:
            ok, reason = self.scope.check(target_path)
            if not ok and reason:
                return GuardDecision(decision="deny", reasons=[reason], policy=self.name)

        tg = self.tool_guards.get(normalized) or self.tool_guards.get(tool_name)
        if tg:
            td, reason = tg.check(tool_input)
            if td == "deny":
                return GuardDecision(decision="deny", reasons=[reason or "tool guard denied"], policy=self.name)
            if td == "approve":
                decision = "approve"
                reasons.append(reason or "requires approval")

        return GuardDecision(decision=decision, reasons=reasons, policy=self.name)

    @classmethod
    def from_yaml(cls, path: str) -> GuardPolicy:
        """Load a guard policy from a YAML file."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "pyyaml is required to load guard policies. Install with: pip install pyyaml"
            ) from e

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        scope_data = data.get("scope", {}) or {}
        scope = ScopeRule(
            allow_paths=scope_data.get("allow_paths") or [],
            deny_paths=scope_data.get("deny_paths") or [],
        )
        tool_guards: dict[str, ToolGuardRule] = {}
        for name, rule in (data.get("tool_guards") or {}).items():
            if not isinstance(rule, dict):
                continue
            tool_guards[name] = ToolGuardRule(
                deny_patterns=rule.get("deny_patterns") or [],
                allow_patterns=rule.get("allow_patterns") or [],
                require_approval_if=rule.get("require_approval_if") or {},
            )
        res = data.get("resource_guards") or {}
        resource_guards = ResourceGuardRule(
            max_tokens_per_execution=res.get("max_tokens_per_execution"),
            max_turns=res.get("max_turns"),
            max_file_writes=res.get("max_file_writes"),
        )
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            scope=scope,
            tool_guards=tool_guards,
            resource_guards=resource_guards,
        )


def resolve_policy_path(policy_dir: str, policy_name: str) -> str:
    """Resolve guard policy YAML path relative to project or package root."""
    filename = f"{policy_name}.yaml"
    candidates = [
        Path(policy_dir) / filename,
        Path(__file__).parent / "policies" / filename,
        Path.cwd() / policy_dir / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Guard policy '{policy_name}' not found. Searched: {searched}")
