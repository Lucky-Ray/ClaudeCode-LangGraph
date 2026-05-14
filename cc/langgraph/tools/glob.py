"""GlobTool — LangChain BaseTool migration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool

MAX_RESULTS = 100


class GlobToolInput(BaseModel):
    pattern: str = Field(description="Glob pattern to match files against")
    path: str | None = Field(default=None, description="Directory to search in (default: cwd)")


class GlobTool(CCBaseTool):
    """Find files by glob pattern."""

    name: str = "Glob"
    description: str = "Fast file pattern matching tool that works with any codebase size."
    args_schema: type[GlobToolInput] = GlobToolInput

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    def _run(self, pattern: str, path: str | None = None) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, pattern: str, path: str | None = None) -> str:
        search_path = path or "."

        if not pattern:
            return "Error: pattern is required"

        base = Path(search_path).resolve()
        if not base.is_dir():
            return f"Error: Directory not found: {search_path}"

        try:
            matches = sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            matches = [m for m in matches if m.is_file()]
        except Exception as e:
            return f"Error: {e}"

        if not matches:
            return "No files found"

        total = len(matches)
        truncated = matches[:MAX_RESULTS]
        result = "\n".join(str(m) for m in truncated)

        if total > MAX_RESULTS:
            result += f"\n\n(... {total - MAX_RESULTS} more files not shown)"

        return result
