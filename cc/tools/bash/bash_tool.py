"""BashTool implementation.

Corresponds to TS: tools/BashTool/BashTool.tsx.
"""

from __future__ import annotations

import logging
from typing import Any

from cc.tools.bash.backend import (
    BashExecutionBackend,
    DEFAULT_TIMEOUT_MS,
    clamp_timeout_ms,
    run_bash_command,
)
from cc.tools.base import Tool, ToolResult, ToolSchema

logger = logging.getLogger(__name__)

BASH_TOOL_NAME = "Bash"

# Read-only single-word commands
_READ_ONLY_SINGLE = frozenset([
    "ls", "cat", "head", "tail", "wc", "du", "df", "file", "stat",
    "which", "whereis", "type", "echo", "printf", "date", "uname",
    "whoami", "id", "env", "printenv", "pwd", "hostname",
])

# Read-only two-word commands (checked as "word1 word2")
_READ_ONLY_TWO_WORD = frozenset([
    "git status", "git log", "git diff", "git show", "git branch",
    "git remote", "git tag", "git rev-parse", "git describe",
])


class BashTool(Tool):
    """Execute shell commands.

    Corresponds to TS: tools/BashTool/BashTool.tsx.
    """

    def __init__(
        self,
        cwd: str | None = None,
        backend: BashExecutionBackend | None = None,
    ) -> None:
        self._cwd = cwd
        self._backend = backend

    def get_name(self) -> str:
        return BASH_TOOL_NAME

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=BASH_TOOL_NAME,
            description="Executes a given bash command and returns its output.",
            input_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional timeout in milliseconds (max 600000)",
                    },
                    "description": {
                        "type": "string",
                        "description": "Clear description of what the command does",
                    },
                },
                "required": ["command"],
            },
        )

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

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        command: str = tool_input.get("command", "")
        timeout_ms = clamp_timeout_ms(tool_input.get("timeout", DEFAULT_TIMEOUT_MS))

        if not command.strip():
            return ToolResult(content="Error: empty command", is_error=True)

        content, is_error = await run_bash_command(
            command,
            cwd=self._cwd,
            timeout_ms=timeout_ms,
            backend=self._backend,
        )
        return ToolResult(content=content, is_error=is_error)
