"""FileEditTool — LangChain BaseTool migration."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from cc.langgraph.tools_base import CCBaseTool
from cc.tools.path_guard import resolve_workspace_path


class FileEditToolInput(BaseModel):
    file_path: str = Field(description="The absolute path to the file to modify")
    old_string: str = Field(description="The text to replace")
    new_string: str = Field(description="The replacement text")
    replace_all: bool = Field(default=False, description="Replace all occurrences (default false)")


class FileEditTool(CCBaseTool):
    """Edit files via string replacement."""

    name: str = "Edit"
    description: str = "Performs exact string replacements in files."
    args_schema: type[FileEditToolInput] = FileEditToolInput
    _workspace_root: str | None = PrivateAttr(default=None)

    def __init__(self, workspace_root: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._workspace_root = workspace_root

    def _run(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        if not file_path:
            return "Error: file_path is required"

        guard = resolve_workspace_path(file_path, workspace_root=self._workspace_root, mode="edit")
        if not guard.allowed or guard.path is None:
            return f"Error: {guard.reason}"
        path = Path(guard.path)
        if not path.is_file():
            return f"Error: File does not exist: {file_path}"

        if old_string == new_string:
            return "Error: old_string and new_string must be different"

        # FIX (check.md #8): Read in binary mode to preserve CRLF line endings.
        try:
            raw_bytes = path.read_bytes()
            content = raw_bytes.decode("utf-8")
        except Exception as e:
            return f"Error reading file: {e}"

        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {file_path}"

        if count > 1 and not replace_all:
            return (
                f"Error: old_string found {count} times in {file_path}."
                " Use replace_all=true or provide more context to make it unique."
            )

        # Perform replacement
        if replace_all:
            new_content = content.replace(old_string, new_string)
        else:
            new_content = content.replace(old_string, new_string, 1)

        # Write back in binary mode
        try:
            path.write_bytes(new_content.encode("utf-8"))
        except Exception as e:
            return f"Error writing file: {e}"

        # Generate diff
        old_lines = content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)
        diff = "".join(difflib.unified_diff(old_lines, new_lines, fromfile=file_path, tofile=file_path))

        return diff or "File updated (no visible diff)"
