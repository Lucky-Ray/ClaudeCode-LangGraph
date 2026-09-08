"""Unit tests for A2ADelegateTool — outbound inter-agent task delegation."""

from __future__ import annotations

import json
from typing import Any

import pytest

from cc.langgraph.tools.a2a_delegate import A2ADelegateTool
from cc.transport.a2a_client import A2AClient


# ── Mock A2AClient ─────────────────────────────────────────────────────


class MockA2AClient:
    """Mock A2AClient that returns preset responses without HTTP calls."""

    def __init__(self, delegate_result: str = "Mock response") -> None:
        self._delegate_result = delegate_result
        self._discover_calls: list[str] = []
        self._delegate_calls: list[tuple[str, str, str]] = []

    async def discover(self, base_url: str) -> dict[str, Any]:
        self._discover_calls.append(base_url)
        return {
            "name": "mock-agent",
            "description": "Mock agent for testing",
            "version": "0.1.0",
            "protocol_version": "0.3.0",
            "capabilities": {"streaming": True},
            "tools": ["bash", "read_file"],
        }

    async def delegate(self, base_url: str, task_description: str, mode: str = "sync") -> str:
        self._delegate_calls.append((base_url, task_description, mode))
        return self._delegate_result

    async def close(self) -> None:
        pass


# ── Tool execution tests ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_arun_sync_success():
    """A2ADelegateTool._arun() discovers agent and delegates task."""
    tool = A2ADelegateTool(known_agents={"reviewer": "http://reviewer:8001"})
    # Monkey-patch A2AClient creation to use mock
    mock_client = MockA2AClient(delegate_result="Review complete: 2 issues found")
    original_init = A2AClient.__init__

    def mock_init(self_client: Any, **kwargs: Any) -> None:
        self_client._external_client = None
        self_client._owned_client = None
        self_client._timeout = 120.0
        self_client._stream_timeout = 300.0

    # We'll patch the module-level import in _arun
    import cc.langgraph.tools.a2a_delegate as a2a_delegate_module
    original_a2a_client_class = a2a_delegate_module.A2AClient

    # Replace A2AClient with a factory that returns our mock
    class MockA2AClientFactory:
        def __new__(cls, **kwargs: Any) -> MockA2AClient:
            return mock_client

    a2a_delegate_module.A2AClient = MockA2AClientFactory  # type: ignore

    try:
        result = await tool._arun(agent_url="reviewer", task_description="Review PR #5")
        assert result == "Review complete: 2 issues found"
        assert len(mock_client._discover_calls) == 1
        assert len(mock_client._delegate_calls) == 1
        assert mock_client._delegate_calls[0][0] == "http://reviewer:8001"
    finally:
        a2a_delegate_module.A2AClient = original_a2a_client_class  # type: ignore


@pytest.mark.asyncio
async def test_arun_resolves_known_name():
    """A2ADelegateTool resolves friendly agent names to URLs."""
    tool = A2ADelegateTool(known_agents={"reviewer": "http://reviewer:8001", "analyst": "http://analyst:8002"})
    mock_client = MockA2AClient(delegate_result="Analysis done")

    import cc.langgraph.tools.a2a_delegate as a2a_delegate_module
    original_a2a_client_class = a2a_delegate_module.A2AClient

    class MockA2AClientFactory:
        def __new__(cls, **kwargs: Any) -> MockA2AClient:
            return mock_client

    a2a_delegate_module.A2AClient = MockA2AClientFactory  # type: ignore

    try:
        result = await tool._arun(agent_url="analyst", task_description="Analyze this")
        assert mock_client._delegate_calls[0][0] == "http://analyst:8002"
    finally:
        a2a_delegate_module.A2AClient = original_a2a_client_class  # type: ignore


@pytest.mark.asyncio
async def test_arun_raw_url():
    """A2ADelegateTool accepts raw URLs when name not in known_agents."""
    tool = A2ADelegateTool(known_agents={})
    mock_client = MockA2AClient(delegate_result="Done")

    import cc.langgraph.tools.a2a_delegate as a2a_delegate_module
    original_a2a_client_class = a2a_delegate_module.A2AClient

    class MockA2AClientFactory:
        def __new__(cls, **kwargs: Any) -> MockA2AClient:
            return mock_client

    a2a_delegate_module.A2AClient = MockA2AClientFactory  # type: ignore

    try:
        result = await tool._arun(agent_url="http://custom-agent:9000", task_description="Do work")
        assert mock_client._delegate_calls[0][0] == "http://custom-agent:9000"
    finally:
        a2a_delegate_module.A2AClient = original_a2a_client_class  # type: ignore


@pytest.mark.asyncio
async def test_arun_discover_failure_continues():
    """A2ADelegateTool continues even if discover() fails — task endpoint may still work."""
    tool = A2ADelegateTool(known_agents={"reviewer": "http://reviewer:8001"})

    class FailDiscoverClient(MockA2AClient):
        async def discover(self, base_url: str) -> dict[str, Any]:
            raise Exception("Network error")

    mock_client = FailDiscoverClient(delegate_result="Still worked")

    import cc.langgraph.tools.a2a_delegate as a2a_delegate_module
    original_a2a_client_class = a2a_delegate_module.A2AClient

    class MockA2AClientFactory:
        def __new__(cls, **kwargs: Any) -> FailDiscoverClient:
            return mock_client

    a2a_delegate_module.A2AClient = MockA2AClientFactory  # type: ignore

    try:
        result = await tool._arun(agent_url="reviewer", task_description="Review")
        assert result == "Still worked"
        assert len(mock_client._delegate_calls) == 1
    finally:
        a2a_delegate_module.A2AClient = original_a2a_client_class  # type: ignore


@pytest.mark.asyncio
async def test_arun_empty_url_returns_error():
    """A2ADelegateTool returns error message when agent_url is empty."""
    tool = A2ADelegateTool(known_agents={})
    result = await tool._arun(agent_url="", task_description="Do something")
    assert "Error" in result


@pytest.mark.asyncio
async def test_arun_empty_task_returns_error():
    """A2ADelegateTool returns error message when task_description is empty."""
    tool = A2ADelegateTool(known_agents={"agent": "http://agent:8001"})
    result = await tool._arun(agent_url="agent", task_description="")
    assert "Error" in result


# ── Dynamic description tests ──────────────────────────────────────────


def test_build_dynamic_description_no_known_agents():
    """Without known_agents, description is the base description."""
    tool = A2ADelegateTool(known_agents={})
    desc = tool.build_dynamic_description()
    assert "Known agents" not in desc
    assert "A2A protocol" in desc


def test_build_dynamic_description_with_known_agents():
    """With known_agents, description lists available agents."""
    tool = A2ADelegateTool(known_agents={
        "reviewer": "http://reviewer:8001",
        "analyst": "http://analyst:8002",
    })
    desc = tool.build_dynamic_description()
    assert "reviewer" in desc
    assert "http://reviewer:8001" in desc
    assert "analyst" in desc


# ── Concurrency safety test ────────────────────────────────────────────


def test_is_concurrency_safe():
    """A2ADelegateTool is concurrency-safe — remote agents are independent."""
    tool = A2ADelegateTool(known_agents={"agent": "http://agent:8001"})
    assert tool.is_concurrency_safe({"agent_url": "agent", "task_description": "test"}) is True