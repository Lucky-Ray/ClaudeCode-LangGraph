"""FileReadTool — LangChain BaseTool migration.

Migrated from cc/tools/file_read/file_read_tool.py.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from cc.langgraph.tools_base import CCBaseTool
from cc.tools.path_guard import resolve_workspace_path

FILE_READ_TOOL_NAME = "Read"
DEFAULT_LIMIT = 2000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".ico"}


class FileReadToolInput(BaseModel):
    file_path: str = Field(description="The absolute path to the file to read")
    offset: int | None = Field(default=1, description="Line number to start reading from")
    limit: int | None = Field(default=DEFAULT_LIMIT, description="Number of lines to read")


class FileReadTool(CCBaseTool):
    """Read file contents."""

    name: str = FILE_READ_TOOL_NAME
    description: str = "Reads a file from the local filesystem."
    args_schema: type[FileReadToolInput] = FileReadToolInput
    _workspace_root: str | None = PrivateAttr(default=None)

    def __init__(self, workspace_root: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._workspace_root = workspace_root

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True  # Reading is always safe

    def _run(self, file_path: str, offset: int = 1, limit: int = DEFAULT_LIMIT) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, file_path: str, offset: int = 1, limit: int = DEFAULT_LIMIT) -> str:
        if not file_path:
            return "Error: file_path is required"

        guard = resolve_workspace_path(file_path, workspace_root=self._workspace_root, mode="read")
        if not guard.allowed or guard.path is None:
            return f"Error: {guard.reason}"
        path = Path(guard.path)
        if not path.exists():
            return f"Error: File does not exist: {file_path}"

        if not path.is_file():
            return f"Error: Not a file: {file_path}"

        # Check if image — return rich content block with base64 data
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            try:
                data = path.read_bytes()
                b64 = base64.b64encode(data).decode("ascii")
                media_type = mimetypes.guess_type(str(path))[0] or "image/png"
                # Return structured content for ToolMessage
                import json
                return json.dumps([{
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": b64},
                }])
            except Exception as e:
                return f"Error reading image: {e}"

        # Read text file with line numbers (cat -n format)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"Error reading file: {e}"

        if not text:
            return f"(file is empty: {file_path})"

        lines = text.splitlines()
        total_lines = len(lines)

        start_idx = max(0, offset - 1)
        end_idx = min(total_lines, start_idx + limit)
        selected = lines[start_idx:end_idx]

        numbered = []
        for i, line in enumerate(selected, start=start_idx + 1):
            numbered.append(f"{i}\t{line}")

        result = "\n".join(numbered)

        if end_idx < total_lines:
            remaining = total_lines - end_idx
            result += f"\n\n(... {remaining} more lines not shown. Use offset/limit to read more.)"

        return result
