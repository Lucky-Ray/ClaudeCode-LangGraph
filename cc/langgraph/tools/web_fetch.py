"""WebFetchTool — LangChain BaseTool migration."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool
from cc.tools.artifacts import externalize_text_if_large, serialize_output_artifact

logger = logging.getLogger(__name__)

MAX_CONTENT_BYTES = 100_000


class WebFetchToolInput(BaseModel):
    url: str = Field(description="The URL to fetch")


class WebFetchTool(CCBaseTool):
    """Fetch a URL and return its content."""

    name: str = "WebFetch"
    description: str = "Fetches a URL and returns its content as text or markdown."
    args_schema: type[WebFetchToolInput] = WebFetchToolInput

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    def _run(self, url: str) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, url: str) -> str:
        content, _metadata = await self._fetch_with_metadata(url)
        return content

    async def ainvoke_with_metadata(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Fetch a URL and return rendered content plus artifact metadata."""
        content, metadata = await self._fetch_with_metadata(str(tool_input.get("url", "")))
        return {"content": content, "metadata": metadata}

    async def _fetch_with_metadata(self, url: str) -> tuple[str, dict[str, Any]]:
        if not url:
            return "Error: url is required", {"is_error": True}

        import httpx

        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
                response = await client.get(url)
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                body = response.text

                if "text/html" in content_type:
                    try:
                        from markdownify import markdownify
                        body = markdownify(body, heading_style="ATX", strip=["script", "style"])
                    except ImportError:
                        pass

                body, artifact = externalize_text_if_large(
                    body,
                    threshold_bytes=MAX_CONTENT_BYTES,
                    preview_chars=MAX_CONTENT_BYTES // 4,
                )
                metadata: dict[str, Any] = {"is_error": False}
                serialized = serialize_output_artifact(artifact)
                if serialized is not None:
                    metadata["artifact"] = serialized
                return body, metadata

        except httpx.HTTPStatusError as e:
            return f"HTTP error {e.response.status_code}: {e}", {"is_error": True}
        except httpx.ConnectError:
            return f"Error: Could not connect to {url}", {"is_error": True}
        except Exception as e:
            return f"Error fetching URL: {e}", {"is_error": True}
