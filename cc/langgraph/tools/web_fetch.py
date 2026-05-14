"""WebFetchTool — LangChain BaseTool migration."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool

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
        if not url:
            return "Error: url is required"

        import httpx

        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
                response = await client.get(url)
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                body = response.text

                if len(body.encode("utf-8")) > MAX_CONTENT_BYTES:
                    body = body[:MAX_CONTENT_BYTES // 4]
                    body += f"\n\n... (content truncated, exceeded {MAX_CONTENT_BYTES} bytes)"

                if "text/html" in content_type:
                    try:
                        from markdownify import markdownify
                        body = markdownify(body, heading_style="ATX", strip=["script", "style"])
                    except ImportError:
                        pass

                return body

        except httpx.HTTPStatusError as e:
            return f"HTTP error {e.response.status_code}: {e}"
        except httpx.ConnectError:
            return f"Error: Could not connect to {url}"
        except Exception as e:
            return f"Error fetching URL: {e}"
