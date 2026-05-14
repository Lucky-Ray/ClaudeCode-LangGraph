"""GrepTool — LangChain BaseTool migration."""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool

DEFAULT_HEAD_LIMIT = 250


class GrepToolInput(BaseModel):
    pattern: str = Field(description="Regex pattern to search for")
    path: str | None = Field(default=None, description="Directory to search in (default: cwd)")
    glob: str | None = Field(default=None, description="File glob filter (e.g. '*.py')")
    output_mode: str | None = Field(default="files_with_matches", description="Output mode: content, files_with_matches, count")


class GrepTool(CCBaseTool):
    """Search file contents using ripgrep or Python re."""

    name: str = "Grep"
    description: str = "Search file contents using regex patterns."
    args_schema: type[GrepToolInput] = GrepToolInput

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    def _run(self, pattern: str, path: str | None = None, glob: str | None = None, output_mode: str = "files_with_matches") -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, pattern: str, path: str | None = None, glob: str | None = None, output_mode: str = "files_with_matches") -> str:
        search_path = path or "."

        if not pattern:
            return "Error: pattern is required"

        # Try ripgrep first, fall back to Python
        rg_path = shutil.which("rg")
        if rg_path:
            return await self._run_ripgrep(rg_path, pattern, search_path, glob, output_mode)
        return self._run_python_grep(pattern, search_path, glob, output_mode)

    async def _run_ripgrep(self, rg_path: str, pattern: str, search_path: str, file_glob: str | None, output_mode: str) -> str:
        args = [rg_path, "--no-heading", "-n"]

        if output_mode == "files_with_matches":
            args.append("-l")
        elif output_mode == "count":
            args.append("-c")

        if file_glob:
            args.extend(["--glob", file_glob])

        args.extend([pattern, search_path])

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
            output = stdout.decode("utf-8", errors="replace")

            if not output.strip():
                return "No matches found"

            lines = output.strip().split("\n")
            if len(lines) > DEFAULT_HEAD_LIMIT:
                lines = lines[:DEFAULT_HEAD_LIMIT]
                output = "\n".join(lines) + f"\n\n(... truncated at {DEFAULT_HEAD_LIMIT} results)"
            else:
                output = "\n".join(lines)

            return output

        except TimeoutError:
            return "Error: Search timed out"
        except Exception as e:
            return f"Error running ripgrep: {e}"

    def _run_python_grep(self, pattern: str, search_path: str, file_glob: str | None, output_mode: str) -> str:
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"Error: Invalid regex: {e}"

        base = Path(search_path).resolve()
        if not base.exists():
            return f"Error: Path not found: {search_path}"

        results: list[str] = []

        # FIX (check.md #6): Use rglob for recursive patterns
        if file_glob:
            if "**" in file_glob:
                rglob_pattern = file_glob.lstrip("*").lstrip("/") or "*"
                files = base.rglob(rglob_pattern)
            else:
                files = base.rglob(file_glob)
        else:
            files = base.rglob("*")

        for filepath in files:
            if not filepath.is_file():
                continue
            try:
                text = filepath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            if output_mode == "files_with_matches":
                if regex.search(text):
                    results.append(str(filepath))
            elif output_mode == "count":
                count = len(regex.findall(text))
                if count > 0:
                    results.append(f"{filepath}:{count}")
            else:
                for i, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        results.append(f"{filepath}:{i}:{line}")

            if len(results) >= DEFAULT_HEAD_LIMIT:
                break

        if not results:
            return "No matches found"

        output = "\n".join(results[:DEFAULT_HEAD_LIMIT])
        if len(results) > DEFAULT_HEAD_LIMIT:
            output += f"\n\n(... truncated at {DEFAULT_HEAD_LIMIT} results)"

        return output
