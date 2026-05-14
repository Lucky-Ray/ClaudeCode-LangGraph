"""BashTool — LangChain BaseTool migration.

Migrated from cc/tools/bash/bash_tool.py.
Changes: Tool ABC -> CCBaseTool(BaseTool), get_schema() -> Pydantic args_schema, execute() -> _arun()
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool

logger = logging.getLogger(__name__)

MAX_OUTPUT_BYTES = 200_000
DEFAULT_TIMEOUT_MS = 120_000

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

    name: str = "Bash"
    description: str = "Executes a given bash command and returns its output."
    args_schema: type[BashToolInput] = BashToolInput

    cwd: str | None = None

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
        timeout_ms = min(timeout, 600_000)
        timeout_s = timeout_ms / 1000.0

        if not command.strip():
            return "Error: empty command"

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_s
                )
            except TimeoutError:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.communicate(), timeout=2.0)
                except (TimeoutError, ProcessLookupError):
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                return f"Command timed out after {timeout_ms}ms"

            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")

            output = stdout
            if stderr:
                output = f"{stdout}\n{stderr}" if stdout else stderr

            if len(output.encode("utf-8")) > MAX_OUTPUT_BYTES:
                truncated = output[:MAX_OUTPUT_BYTES // 4]
                output = f"{truncated}\n\n... (output truncated, exceeded {MAX_OUTPUT_BYTES} bytes)"

            exit_code = proc.returncode or 0
            if exit_code != 0:
                output = f"{output}\n\nExit code: {exit_code}" if output else f"Exit code: {exit_code}"

            return output or "(no output)"

        except Exception as e:
            return f"Error executing command: {e}"
