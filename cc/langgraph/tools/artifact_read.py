"""ArtifactReadTool — retrieve externalized tool output."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool
from cc.tools.artifacts import read_text_artifact


class ArtifactReadInput(BaseModel):
    artifact_id: str = Field(description="Artifact ID or artifact:// URI")
    offset: int = Field(default=0, description="Character offset to start reading")
    limit: int = Field(default=50000, description="Maximum characters to return")


class ArtifactReadTool(CCBaseTool):
    """Read externally stored tool output artifacts."""

    name: str = "ArtifactRead"
    description: str = (
        "Reads externally stored large tool output by artifact_id or artifact:// URI."
    )
    args_schema: type[ArtifactReadInput] = ArtifactReadInput

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    def _run(self, artifact_id: str, offset: int = 0, limit: int = 50000) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, artifact_id: str, offset: int = 0, limit: int = 50000) -> str:
        if not artifact_id:
            return "Error: artifact_id is required"
        return read_text_artifact(artifact_id, offset=offset, limit=limit)
