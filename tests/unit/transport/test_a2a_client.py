"""Unit tests for A2AClient — outbound inter-agent communication."""

from __future__ import annotations

import json
from typing import Any

import pytest

from cc.transport.a2a_client import A2AClient, A2AClientError, AgentCard
from cc.transport.a2a_schema import (
    Message,
    Part,
    TaskRequest,
    TaskResponse,
    TaskStatus,
    TaskStatusUpdate,
)


# ── Fake httpx client ──────────────────────────────────────────────────


class FakeResponse:
    """Minimal httpx.Response stub for testing."""

    def __init__(self, data: Any, status_code: int = 200) -> None:
        self._data = data
        self.status_code = status_code

    def json(self) -> Any:
        return self._data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            try:
                from httpx import HTTPStatusError, Request, Response
                request = Request("GET", "http://test")
                response = Response(status_code=self.status_code, request=request)
                raise HTTPStatusError(f"HTTP {self.status_code}", request=request, response=response)
            except ImportError:
                raise Exception(f"HTTP {self.status_code}")

    @property
    def text(self) -> str:
        return json.dumps(self._data)


class FakeAsyncClient:
    """Stub httpx.AsyncClient that returns preset responses."""

    def __init__(self, responses: dict[str, FakeResponse] | None = None) -> None:
        self._responses = responses or {}
        self._stream_lines: list[str] = []

    def set_stream_lines(self, lines: list[str]) -> None:
        self._stream_lines = lines

    async def get(self, url: str) -> FakeResponse:
        if url in self._responses:
            return self._responses[url]
        return FakeResponse({"name": "test-agent", "description": "test", "version": "0.1.0", "protocol_version": "0.3.0", "capabilities": {"streaming": True}, "tools": ["bash", "read_file"]})

    async def post(self, url: str, json: Any = None) -> FakeResponse:
        if url in self._responses:
            return self._responses[url]
        # Default: return a completed task response
        return FakeResponse({
            "id": "task-1",
            "status": "completed",
            "message": {"role": "agent", "parts": [{"type": "text", "text": "Done"}]},
        })

    class FakeStreamContext:
        """Fake async context manager for streaming responses."""

        def __init__(self, lines: list[str]) -> None:
            self._lines = lines

        async def __aenter__(self) -> "FakeStreamContext":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        def raise_for_status(self) -> None:
            pass

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamContext:
        return self.FakeStreamContext(self._stream_lines)

    async def aclose(self) -> None:
        pass


# ── Discover tests ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_discover_success():
    """discover() fetches and parses Agent Card."""
    card_data = {
        "name": "review-agent",
        "description": "Code review specialist",
        "version": "0.1.0",
        "protocol_version": "0.3.0",
        "capabilities": {"streaming": True, "hitl": False},
        "tools": ["bash", "read_file", "grep"],
        "skills": [],
        "endpoints": {"a2a_task": "/.a2a/task"},
    }
    fake = FakeAsyncClient(responses={
        "http://review-agent:8001/.well-known/agent-card.json": FakeResponse(card_data),
    })
    client = A2AClient(http_client=fake)
    result = await client.discover("http://review-agent:8001")
    assert result["name"] == "review-agent"
    assert result["tools"] == ["bash", "read_file", "grep"]


@pytest.mark.asyncio
async def test_discover_failure():
    """discover() raises A2AClientError on HTTP failure."""
    fake = FakeAsyncClient(responses={
        "http://bad-host/.well-known/agent-card.json": FakeResponse({}, status_code=500),
    })
    client = A2AClient(http_client=fake)
    with pytest.raises(A2AClientError):
        await client.discover("http://bad-host")


# ── Send task tests ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_send_task_success():
    """send_task() posts TaskRequest and returns TaskResponse."""
    response_data = {
        "id": "task-42",
        "status": "completed",
        "message": {"role": "agent", "parts": [{"type": "text", "text": "Review complete: 3 issues found"}]},
        "artifacts": [],
    }
    fake = FakeAsyncClient(responses={
        "http://review-agent:8001/.a2a/task": FakeResponse(response_data),
    })
    client = A2AClient(http_client=fake)
    task = TaskRequest(
        message=Message(role="user", parts=[Part(type="text", text="Review PR #42")]),
    )
    result = await client.send_task("http://review-agent:8001", task)
    assert result.id == "task-42"
    assert result.status == TaskStatus.COMPLETED
    assert result.message is not None
    assert result.message.text == "Review complete: 3 issues found"


@pytest.mark.asyncio
async def test_send_task_failure():
    """send_task() raises A2AClientError on HTTP failure."""
    fake = FakeAsyncClient(responses={
        "http://bad-host/.a2a/task": FakeResponse({}, status_code=500),
    })
    client = A2AClient(http_client=fake)
    task = TaskRequest(message=Message(role="user", parts=[Part(type="text", text="test")]))
    with pytest.raises(A2AClientError):
        await client.send_task("http://bad-host", task)


# ── Stream task tests ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_task_success():
    """stream_task() yields TaskStatusUpdate events from SSE stream."""
    updates = [
        "data: " + json.dumps({"status": "submitted", "timestamp": 1.0}),
        "data: " + json.dumps({"status": "working", "message": {"role": "agent", "parts": [{"type": "text", "text": "Starting review..."}]}, "timestamp": 2.0}),
        "data: " + json.dumps({"status": "completed", "message": {"role": "agent", "parts": [{"type": "text", "text": "Review done"}]}, "timestamp": 3.0}),
    ]
    fake = FakeAsyncClient()
    fake.set_stream_lines(updates)
    client = A2AClient(http_client=fake)
    task = TaskRequest(message=Message(role="user", parts=[Part(type="text", text="Review")]))

    collected = []
    async for update in client.stream_task("http://review-agent:8001", task):
        collected.append(update)

    assert len(collected) == 3
    assert collected[0].status == TaskStatus.SUBMITTED
    assert collected[1].status == TaskStatus.WORKING
    assert collected[2].status == TaskStatus.COMPLETED
    assert collected[2].message.text == "Review done"


@pytest.mark.asyncio
async def test_stream_task_error_in_stream():
    """stream_task() raises A2AClientError on remote agent error."""
    updates = [
        "data: " + json.dumps({"error": "Agent crashed"}),
    ]
    fake = FakeAsyncClient()
    fake.set_stream_lines(updates)
    client = A2AClient(http_client=fake)
    task = TaskRequest(message=Message(role="user", parts=[Part(type="text", text="test")]))

    with pytest.raises(A2AClientError, match="Remote agent error"):
        async for _ in client.stream_task("http://bad-host", task):
            pass


# ── Delegate helper tests ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delegate_sync():
    """delegate() with mode='sync' returns response text."""
    response_data = {
        "id": "task-1",
        "status": "completed",
        "message": {"role": "agent", "parts": [{"type": "text", "text": "Analysis complete"}]},
    }
    fake = FakeAsyncClient(responses={
        "http://analyst:8002/.a2a/task": FakeResponse(response_data),
        "http://analyst:8002/.well-known/agent-card.json": FakeResponse({"name": "analyst"}),
    })
    client = A2AClient(http_client=fake)
    result = await client.delegate("http://analyst:8002", "Analyze this data")
    assert result == "Analysis complete"


@pytest.mark.asyncio
async def test_delegate_stream():
    """delegate() with mode='stream' accumulates streaming text."""
    updates = [
        "data: " + json.dumps({"status": "working", "message": {"role": "agent", "parts": [{"type": "text", "text": "Working..."}]}, "timestamp": 1.0}),
        "data: " + json.dumps({"status": "completed", "message": {"role": "agent", "parts": [{"type": "text", "text": "Final answer"}]}, "timestamp": 2.0}),
    ]
    fake = FakeAsyncClient()
    fake.set_stream_lines(updates)
    client = A2AClient(http_client=fake)
    result = await client.delegate("http://agent:8001", "Do this", mode="stream")
    assert result == "Final answer"


# ── AgentCard tests ────────────────────────────────────────────────────


def test_agent_card_properties():
    """AgentCard wraps raw dict with typed property access."""
    raw = {
        "name": "review-agent",
        "description": "Code review specialist",
        "version": "0.1.0",
        "protocol_version": "0.3.0",
        "capabilities": {"streaming": True, "hitl": True},
        "tools": ["bash", "read_file", "grep"],
        "skills": ["review"],
        "endpoints": {"a2a_task": "/.a2a/task"},
    }
    card = AgentCard(raw)
    assert card.name == "review-agent"
    assert card.has_streaming() is True
    assert card.has_hitl() is True
    assert card.has_tool("bash") is True
    assert card.has_tool("write_file") is False


def test_agent_card_summary():
    """AgentCard.summary() produces a concise one-line description."""
    raw = {
        "name": "review-agent",
        "description": "Code review specialist",
        "tools": ["bash", "read_file", "grep", "file_edit", "file_write", "glob"],
    }
    card = AgentCard(raw)
    summary = card.summary()
    assert "review-agent" in summary
    assert "bash" in summary
    assert "+1 more" in summary  # 6 tools, show 5, rest=1


def test_agent_card_empty_tools():
    """AgentCard with no tools shows 'none' in summary."""
    card = AgentCard({"name": "empty", "description": "no tools", "tools": []})
    assert "none" in card.summary()


# ── Close / lifecycle tests ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_close_owned_client():
    """close() shuts down the internally-created client."""
    client = A2AClient()  # no external client → will create own
    _ = await client._get_client()  # trigger lazy creation
    assert client._owned_client is not None
    await client.close()
    assert client._owned_client is None


@pytest.mark.asyncio
async def test_close_does_not_touch_external_client():
    """close() does not close an externally-provided client."""
    fake = FakeAsyncClient()
    client = A2AClient(http_client=fake)
    await client.close()
    # fake client is still usable
    resp = await fake.get("http://test/.well-known/agent-card.json")
    assert resp.status_code == 200