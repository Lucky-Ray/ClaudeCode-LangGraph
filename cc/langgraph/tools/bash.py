"""BashTool — LangChain BaseTool migration.

Migrated from cc/tools/bash/bash_tool.py.
Changes: Tool ABC -> CCBaseTool(BaseTool), get_schema() -> Pydantic args_schema, execute() -> _arun()
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cc.langgraph.tools_base import CCBaseTool
from cc.tools.bash.backend import DEFAULT_TIMEOUT_MS, clamp_timeout_ms, run_bash_command
from cc.tools.bash.backend import (
    run_bash_command_with_result,
    serialize_bash_sandbox_decision,
)
from cc.tools.bash.risk import assess_bash_security_risk

_READ_ONLY_SINGLE = frozenset([
    "ls", "cat", "head", "tail", "wc", "du", "df", "file", "stat",
    "which", "whereis", "type", "echo", "printf", "date", "uname",
    "whoami", "id", "env", "printenv", "pwd", "hostname",
])

_READ_ONLY_TWO_WORD = frozenset([
    "git status", "git log", "git diff", "git show", "git branch",
    "git remote", "git tag", "git rev-parse", "git describe",
])


class BashToolInput(BaseModel):
    command: str = Field(description="The command to execute")
    timeout: int | None = Field(default=120000, description="Optional timeout in milliseconds (max 600000)")
    description: str | None = Field(default=None, description="Clear description of what the command does")


class BashTool(CCBaseTool):
    """Execute shell commands."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "Bash"
    description: str = "Executes a given bash command and returns its output."
    args_schema: type[BashToolInput] = BashToolInput

    cwd: str | None = None
    backend: Any = None

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        """Read-only commands are concurrency safe.

        FIX (check.md #2): Check both single-word and two-word command prefixes.
        """
        command = tool_input.get("command", "").strip()
        words = command.split()
        if not words:
            return False
        if words[0] in _READ_ONLY_SINGLE:
            return True
        return len(words) >= 2 and f"{words[0]} {words[1]}" in _READ_ONLY_TWO_WORD

    def _run(self, command: str, timeout: int = DEFAULT_TIMEOUT_MS, description: str = "") -> str:
        """Sync execution (not recommended, use _arun instead)."""
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, command: str, timeout: int = DEFAULT_TIMEOUT_MS, description: str = "") -> str:
        """Execute a bash command asynchronously."""
        timeout_ms = clamp_timeout_ms(timeout)

        if not command.strip():
            return "Error: empty command"

        content, _ = await run_bash_command(
            command,
            cwd=self.cwd,
            timeout_ms=timeout_ms,
            backend=self.backend,
        )
        return content

    async def ainvoke_with_metadata(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute Bash and return rendered content plus audit metadata."""
        command = tool_input.get("command", "")
        timeout_ms = clamp_timeout_ms(tool_input.get("timeout", DEFAULT_TIMEOUT_MS))
        if not command.strip():
            return {"content": "Error: empty command", "metadata": {}}

        content, is_error, raw = await run_bash_command_with_result(
            command,
            cwd=self.cwd,
            timeout_ms=timeout_ms,
            backend=self.backend,
        )
        metadata: dict[str, Any] = {"is_error": is_error}
        sandbox = serialize_bash_sandbox_decision(raw.sandbox)
        if sandbox is not None:
            metadata["sandbox"] = sandbox
        metadata["security_risk"] = assess_bash_security_risk(command)
        return {"content": content, "metadata": metadata}
