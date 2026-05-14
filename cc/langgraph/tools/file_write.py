"""FileWriteTool — LangChain BaseTool migration."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool


class FileWriteToolInput(BaseModel):
    file_path: str = Field(description="The absolute path to the file to write")
    content: str = Field(description="The content to write to the file")


class FileWriteTool(CCBaseTool):
    """Write files atomically."""

    name: str = "Write"
    description: str = "Writes a file to the local filesystem."
    args_schema: type[FileWriteToolInput] = FileWriteToolInput

    def _run(self, file_path: str, content: str) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, file_path: str, content: str) -> str:
        if not file_path:
            return "Error: file_path is required"

        path = Path(file_path)

        # Create parent directories
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            return f"Error creating directories: {e}"

        # Atomic write: write to temp file then rename
        try:
            fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                os.replace(tmp_path, str(path))
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
                raise
        except Exception as e:
            return f"Error writing file: {e}"

        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"Successfully wrote {line_count} lines to {file_path}"
