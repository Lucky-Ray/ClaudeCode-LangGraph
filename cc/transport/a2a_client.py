"""A2A Client — outbound inter-agent communication.

Provides the client half of the A2A protocol: discover remote agents,
send tasks synchronously or stream them via SSE.
Complements the server-side A2A transport (cc/transport/a2a.py)
which handles inbound task requests.

Based on: https://google.github.io/A2A/
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

from cc.transport.a2a_schema import (
    TaskRequest,
    TaskResponse,
    TaskStatus,
    TaskStatusUpdate,
)

logger = logging.getLogger(__name__)

# Timeout defaults — agent tasks can be slow (LLM calls, tool execution)
_DEFAULT_TIMEOUT = 120.0  # seconds for sync tasks
_DEFAULT_STREAM_TIMEOUT = 300.0  # longer for streaming
_AGENT_CARD_PATH = "/.well-known/agent-card.json"
_A2A_TASK_PATH = "/.a2a/task"
_A2A_TASK_STREAM_PATH = "/.a2a/task/stream"


class A2AClient:
    """Outbound A2A client — discover and delegate tasks to remote agents.

    Usage:
        client = A2AClient()
        card = await client.discover("http://review-agent:8001")
        response = await client.send_task("http://review-agent:8001", TaskRequest(...))
        # or streaming:
        for update in await client.stream_task("http://review-agent:8001", TaskRequest(...)):
            print(update.status)
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        stream_timeout: float = _DEFAULT_STREAM_TIMEOUT,
    ) -> None:
        self._external_client = http_client
        self._timeout = timeout
        self._stream_timeout = stream_timeout
        self._owned_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or lazily create the HTTP client."""
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self._timeout)
        return self._owned_client

    async def close(self) -> None:
        """Close the owned HTTP client (external client is not touched)."""
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def discover(self, base_url: str) -> dict[str, Any]:
        """Fetch the remote agent's Agent Card for capability discovery.

        GET /.well-known/agent-card.json → parsed dict
        """
        client = await self._get_client()
        url = f"{base_url.rstrip('/')}{_AGENT_CARD_PATH}"
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            logger.warning("A2A discover failed for %s: %s", url, e)
            raise A2AClientError(f"Failed to discover agent at {url}: {e}") from e

    async def send_task(
        self,
        base_url: str,
        task: TaskRequest,
    ) -> TaskResponse:
        """Send a task synchronously — wait for the full response.

        POST /.a2a/task → TaskResponse
        """
        client = await self._get_client()
        url = f"{base_url.rstrip('/')}{_A2A_TASK_PATH}"
        payload = task.to_dict()

        try:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return TaskResponse.from_dict(data)
        except httpx.HTTPError as e:
            logger.warning("A2A send_task failed for %s: %s", url, e)
            raise A2AClientError(f"Failed to send task to {url}: {e}") from e

    async def stream_task(
        self,
        base_url: str,
        task: TaskRequest,
    ) -> AsyncIterator[TaskStatusUpdate]:
        """Send a task with streaming — receive SSE status updates.

        POST /.a2a/task/stream → SSE stream of TaskStatusUpdate events.

        Yields TaskStatusUpdate objects as they arrive.
        The stream ends when status becomes COMPLETED, FAILED, or CANCELED.
        """
        client = await self._get_client()
        url = f"{base_url.rstrip('/')}{_A2A_TASK_STREAM_PATH}"
        payload = task.to_dict()

        terminal_statuses = {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELED,
        }

        try:
            async with client.stream(
                "POST",
                url,
                json=payload,
                timeout=self._stream_timeout,
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue

                    data_str = line[len("data: "):]
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        logger.debug("A2A stream: skipping non-JSON line: %s", data_str)
                        continue

                    if "error" in data:
                        raise A2AClientError(f"Remote agent error: {data['error']}")

                    update = TaskStatusUpdate.from_dict(data)
                    yield update

                    if update.status in terminal_statuses:
                        return

        except httpx.HTTPError as e:
            logger.warning("A2A stream_task failed for %s: %s", url, e)
            raise A2AClientError(f"Failed to stream task from {url}: {e}") from e

    async def delegate(self, base_url: str, task_description: str, mode: str = "sync") -> str:
        """High-level helper: send a text task and return the response text.

        Args:
            base_url: Remote agent base URL (e.g. "http://review-agent:8001").
            task_description: What you want the remote agent to do.
            mode: "sync" for synchronous, "stream" for streaming.

        Returns:
            The final text response from the remote agent.
        """
        from cc.transport.a2a_schema import Message, Part

        task = TaskRequest(
            message=Message(
                role="user",
                parts=[Part(type="text", text=task_description)],
            ),
        )

        if mode == "stream":
            result_text = ""
            async for update in self.stream_task(base_url, task):
                if update.message and update.message.text:
                    result_text = update.message.text
                if update.status == TaskStatus.COMPLETED:
                    return result_text
                if update.status == TaskStatus.FAILED:
                    return f"[Remote agent failed] {result_text}"
            return result_text

        # sync mode
        response = await self.send_task(base_url, task)
        if response.status == TaskStatus.COMPLETED and response.message:
            return response.message.text
        if response.status == TaskStatus.FAILED and response.message:
            return f"[Remote agent failed] {response.message.text}"
        return f"[Remote agent returned status: {response.status.value}]"


class A2AClientError(Exception):
    """Error raised by A2AClient on HTTP or protocol failures."""


class AgentCard:
    """Parsed Agent Card with convenience accessors.

    Wraps the raw dict from discover() with typed property access.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw

    @property
    def name(self) -> str:
        return self._raw.get("name", "")

    @property
    def description(self) -> str:
        return self._raw.get("description", "")

    @property
    def version(self) -> str:
        return self._raw.get("version", "")

    @property
    def protocol_version(self) -> str:
        return self._raw.get("protocol_version", "")

    @property
    def capabilities(self) -> dict[str, Any]:
        return self._raw.get("capabilities", {})

    @property
    def tools(self) -> list[str]:
        return self._raw.get("tools", [])

    @property
    def skills(self) -> list[str]:
        return self._raw.get("skills", [])

    @property
    def endpoints(self) -> dict[str, str]:
        return self._raw.get("endpoints", {})

    @property
    def raw(self) -> dict[str, Any]:
        return self._raw

    def has_streaming(self) -> bool:
        return self.capabilities.get("streaming", False)

    def has_hitl(self) -> bool:
        return self.capabilities.get("hitl", False)

    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self.tools

    def summary(self) -> str:
        """One-line summary for injection into tool description."""
        tools_str = ", ".join(self.tools[:5]) if self.tools else "none"
        if len(self.tools) > 5:
            tools_str += f" (+{len(self.tools) - 5} more)"
        return f"{self.name}: {self.description} [tools: {tools_str}]"