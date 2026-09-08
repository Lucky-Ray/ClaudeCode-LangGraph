"""Tests for CrossEncoderReranker and rerank_results (Batch 40)."""

from __future__ import annotations

from typing import Any

import pytest

from cc.memory.rerank import CrossEncoderReranker, rerank_results


class FakeCrossEncoderReranker(CrossEncoderReranker):
    """Reranker with fake cross-encoder for testing."""

    def __init__(self) -> None:
        # Skip parent __init__ which tries to load real model
        self._model_name = "fake"
        self._model = None
        self._available = True

    def rerank(self, query, documents, top_k=5):
        """Fake rerank: score by keyword overlap between query and content."""
        scored = []
        for doc in documents:
            content = doc.get("content", "")
            # Simple scoring: count word overlap
            overlap = len(set(query.lower().split()) & set(content.lower().split()))
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = float(overlap)
            scored.append(doc_copy)

        scored.sort(key=lambda d: d["rerank_score"], reverse=True)
        return scored[:top_k]


@pytest.fixture
def fake_reranker() -> FakeCrossEncoderReranker:
    return FakeCrossEncoderReranker()


class TestCrossEncoderReranker:
    """Test CrossEncoderReranker — cross-encoder reranking."""

    def test_rerank_basic(self, fake_reranker):
        """Reranking produces sorted results with rerank_score."""
        docs = [
            {"id": "d1", "content": "auth bug fix in resilience.py", "distance": 0.2},
            {"id": "d2", "content": "retry logic with backoff", "distance": 0.3},
            {"id": "d3", "content": "auth module handles tokens", "distance": 0.4},
        ]
        result = fake_reranker.rerank("auth bug", docs, top_k=2)
        assert len(result) == 2
        assert "rerank_score" in result[0]
        # "auth" appears in both d1 and d3, but d1 also has "bug"
        assert result[0]["rerank_score"] >= result[1]["rerank_score"]

    def test_rerank_empty_documents(self, fake_reranker):
        """Empty document list returns empty result."""
        result = fake_reranker.rerank("test", [], top_k=5)
        assert result == []

    def test_rerank_top_k_limit(self, fake_reranker):
        """top_k limits number of returned documents."""
        docs = [{"id": f"d{i}", "content": f"doc {i}", "distance": 0.1} for i in range(10)]
        result = fake_reranker.rerank("doc", docs, top_k=3)
        assert len(result) == 3

    def test_rerank_preserves_metadata(self, fake_reranker):
        """Original document fields preserved after reranking."""
        docs = [
            {"id": "d1", "content": "test content", "distance": 0.2, "metadata": {"scope": "/p"}},
        ]
        result = fake_reranker.rerank("test", docs, top_k=1)
        assert result[0]["id"] == "d1"
        assert result[0]["metadata"] == {"scope": "/p"}
        assert "rerank_score" in result[0]


class TestRerankResults:
    """Test rerank_results convenience function."""

    def test_rerank_disabled(self):
        """use_rerank=False returns results unchanged."""
        docs = [{"id": "d1", "content": "test", "distance": 0.2}]
        result = rerank_results("test", docs, top_k=5, use_rerank=False)
        assert len(result) == 1
        assert "rerank_score" not in result[0]

    def test_rerank_empty_results(self):
        """Empty results list returns empty."""
        result = rerank_results("test", [], top_k=5, use_rerank=True)
        assert result == []

    def test_rerank_top_k_truncation(self):
        """Results truncated to top_k when rerank disabled."""
        docs = [{"id": f"d{i}", "content": f"doc {i}"} for i in range(10)]
        result = rerank_results("test", docs, top_k=3, use_rerank=False)
        assert len(result) == 3


class TestRerankerUnavailable:
    """Test behavior when cross-encoder model unavailable."""

    def test_unavailable_reranker(self):
        """Real reranker without model installation reports unavailable."""
        reranker = CrossEncoderReranker()
        # Will likely be unavailable in test environment (no sentence-transformers)
        # This test just verifies the fallback path works
        if not reranker.available:
            docs = [{"id": "d1", "content": "test", "distance": 0.2}]
            result = reranker.rerank("test", docs, top_k=1)
            assert len(result) == 1
            assert "rerank_score" not in result[0]