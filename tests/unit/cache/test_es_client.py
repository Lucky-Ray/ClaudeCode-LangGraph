"""Tests for L2 Elasticsearch conversation history (cc.cache.es_client + HistorySearchTool)."""

from __future__ import annotations

from typing import Any

import pytest

from cc.cache.es_client import ESClient
from cc.langgraph.tools.history_search import HistorySearchTool


# ---------------------------------------------------------------------------
# Fake Elasticsearch client (in-memory)
# ---------------------------------------------------------------------------


class FakeESIndices:
    """Mock ES indices API."""

    def __init__(self, store: dict) -> None:
        self._store = store

    def exists(self, index: str) -> bool:
        return index in self._store

    def create(self, index: str, mappings: dict | None = None) -> None:
        if index not in self._store:
            self._store[index] = {}


class FakeES:
    """In-memory Elasticsearch mock supporting index/search/delete_by_query."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, dict]] = {}  # index -> {doc_id -> doc}
        self.indices = FakeESIndices(self._store)

    def ping(self) -> bool:
        return True

    def index(self, index: str, id: str, document: dict) -> None:
        if index not in self._store:
            self._store[index] = {}
        self._store[index][id] = document

    def search(self, index: str, body: dict) -> dict:
        if index not in self._store:
            return {"hits": {"hits": []}}

        query_text = ""
        must = body.get("query", {}).get("bool", {}).get("must", [])
        for clause in must:
            if "match" in clause:
                query_text = clause["match"].get("content", {}).get("query", "")

        filters = body.get("query", {}).get("bool", {}).get("filter", [])
        filter_terms: dict[str, str] = {}
        for f in filters:
            if "term" in f:
                for field, value in f["term"].items():
                    filter_terms[field] = value

        limit = body.get("size", 10)
        hits = []
        for doc_id, doc in self._store.get(index, {}).items():
            content = doc.get("content", "")
            if query_text.lower() in content.lower():
                match = True
                for field, value in filter_terms.items():
                    if doc.get(field) != value:
                        match = False
                        break
                if match:
                    hits.append({"_id": doc_id, "_score": 1.0, "_source": doc})

        hits.sort(key=lambda h: h.get("_score", 0), reverse=True)
        return {"hits": {"hits": hits[:limit]}}

    def delete_by_query(self, index: str, body: dict) -> None:
        if index not in self._store:
            return
        term = body.get("query", {}).get("term", {})
        field, value = next(iter(term.items()), ("session_id", ""))
        to_delete = [
            doc_id for doc_id, doc in self._store[index].items()
            if doc.get(field) == value
        ]
        for doc_id in to_delete:
            del self._store[index][doc_id]


class FailingES:
    """ES mock that raises on every operation."""

    def ping(self) -> None:
        raise ConnectionError("ES down")

    def index(self, **kwargs: Any) -> None:
        raise ConnectionError("ES down")

    def search(self, **kwargs: Any) -> None:
        raise ConnectionError("ES down")

    def delete_by_query(self, **kwargs: Any) -> None:
        raise ConnectionError("ES down")


# Helper to create a fully-wired ESClient with fake ES
def _make_client(fake: FakeES | None = None, index: str = "cc_conversation") -> ESClient:
    """Create ESClient with injected fake ES, bypassing __init__."""
    f = fake or FakeES()
    client = ESClient.__new__(ESClient)
    client._client = f
    client._index = index
    client._available = True
    client._url = "http://localhost:9200"
    client._user = "elastic"
    client._password = "123456"
    # Create the index
    if not f.indices.exists(index):
        f.indices.create(index)
    return client


# ---------------------------------------------------------------------------
# ESClient tests
# ---------------------------------------------------------------------------


class TestESClientIndexing:
    """Test conversation indexing and search."""

    def test_index_and_search(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "How do I fix the auth bug?")
        results = client.search_conversation("auth bug")
        assert len(results) == 1
        assert results[0]["content"] == "How do I fix the auth bug?"
        assert results[0]["role"] == "user"

    def test_search_filter_by_session(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "auth bug in session 1")
        client.index_conversation("s2", 0, "user", "auth bug in session 2")
        results = client.search_conversation("auth bug", session_id="s1")
        assert len(results) == 1
        assert results[0]["session_id"] == "s1"

    def test_search_filter_by_role(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "fix the bug")
        client.index_conversation("s1", 1, "compact_summary", "bug was in auth module")
        results = client.search_conversation("bug", role="compact_summary")
        assert len(results) == 1
        assert results[0]["role"] == "compact_summary"

    def test_delete_session(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "message 1")
        client.index_conversation("s1", 1, "assistant", "reply 1")
        client.index_conversation("s2", 0, "user", "message 2")
        client.delete_session("s1")
        # s1 should be gone
        results_s1 = client.search_conversation("message", session_id="s1")
        assert len(results_s1) == 0
        # s2 should still exist
        results_s2 = client.search_conversation("message", session_id="s2")
        assert len(results_s2) == 1

    def test_no_match(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "hello world")
        results = client.search_conversation("completely different topic")
        assert len(results) == 0

    def test_tools_used_metadata(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 1, "assistant", "used grep to find", tools_used=["grep", "bash"])
        results = client.search_conversation("grep")
        assert results[0]["tools_used"] == ["grep", "bash"]

    def test_project_hash_metadata(self) -> None:
        client = _make_client()
        client.index_conversation("s1", 0, "user", "project A work", project_hash="hash_a")
        results = client.search_conversation("project A", project_hash="hash_a")
        assert len(results) == 1


class TestESClientDegradation:
    """ES unavailable — graceful degradation."""

    def test_failing_es_index_no_crash(self) -> None:
        client = ESClient.__new__(ESClient)
        client._client = FailingES()
        client._index = "cc_conversation"
        client._available = True
        client._url = "http://localhost:9200"
        client._user = "elastic"
        client._password = "123456"
        # index_conversation should swallow the ConnectionError
        client.index_conversation("s1", 0, "user", "test")

    def test_failing_es_search_returns_empty(self) -> None:
        client = ESClient.__new__(ESClient)
        client._client = FailingES()
        client._index = "cc_conversation"
        client._available = True
        results = client.search_conversation("test")
        assert results == []

    def test_failing_es_delete_no_crash(self) -> None:
        client = ESClient.__new__(ESClient)
        client._client = FailingES()
        client._index = "cc_conversation"
        client._available = True
        client.delete_session("s1")

    def test_unavailable_returns_empty(self) -> None:
        client = ESClient.__new__(ESClient)
        client._client = None
        client._available = False
        assert client.search_conversation("test") == []
        assert not client.available

    def test_available_property(self) -> None:
        client = _make_client()
        assert client.available is True

    def test_unavailable_after_init_failure(self) -> None:
        client = ESClient.__new__(ESClient)
        client._available = False
        assert not client.available


# ---------------------------------------------------------------------------
# HistorySearchTool tests
# ---------------------------------------------------------------------------


class TestHistorySearchTool:
    """Test the history_search tool."""

    def _make_tool(self) -> HistorySearchTool:
        client = _make_client()
        return HistorySearchTool(es_client=client)

    def test_search_returns_results(self) -> None:
        tool = self._make_tool()
        tool._es_client.index_conversation("s1", 0, "user", "auth bug fix discussion")
        tool._es_client.index_conversation("s1", 1, "compact_summary", "fixed auth by updating token validation")
        result = tool._run(query="auth")
        assert "Found" in result
        assert "auth" in result.lower()

    def test_search_no_results(self) -> None:
        tool = self._make_tool()
        result = tool._run(query="nonexistent topic")
        assert "No matching history" in result

    def test_search_no_es_client(self) -> None:
        tool = HistorySearchTool(es_client=None)
        result = tool._run(query="test")
        assert "not available" in result

    def test_search_with_unavailable_es(self) -> None:
        client = ESClient.__new__(ESClient)
        client._available = False
        client._client = None
        tool = HistorySearchTool(es_client=client)
        result = tool._run(query="test")
        assert "not available" in result

    def test_concurrency_safe(self) -> None:
        tool = self._make_tool()
        assert tool.is_concurrency_safe() is True

    def test_compact_summary_labeled(self) -> None:
        tool = self._make_tool()
        tool._es_client.index_conversation("s1", 0, "compact_summary", "summary of auth work")
        result = tool._run(query="auth")
        assert "compact summary" in result

    def test_content_truncation(self) -> None:
        tool = self._make_tool()
        long_content = "word " * 200  # ~1000 chars
        tool._es_client.index_conversation("s1", 0, "user", long_content)
        result = tool._run(query="word")
        assert "..." in result


# ---------------------------------------------------------------------------
# Integration: build_tool_list with history_search
# ---------------------------------------------------------------------------


class TestBuildToolListWithMemory:
    """Test that build_tool_list conditionally registers MemorySearchTool."""

    def test_memory_search_not_registered_by_default(self) -> None:
        from cc.langgraph.tools import build_tool_list
        tools = build_tool_list(cwd="/tmp")
        tool_names = [t.name for t in tools]
        assert "memory_search" not in tool_names

    def test_memory_search_flag_does_not_crash(self) -> None:
        """When memory_search_enabled=True, build_tool_list handles vector backend unavailability gracefully."""
        from cc.langgraph.tools import build_tool_list
        tools = build_tool_list(cwd="/tmp", memory_search_enabled=True)
        # In test env without real vector backend, tool won't register but no crash
        tool_names = [t.name for t in tools]
        assert isinstance(tool_names, list)
        # In test env without real ES, tool won't register but no crash
        tool_names = [t.name for t in tools]
        assert isinstance(tool_names, list)
