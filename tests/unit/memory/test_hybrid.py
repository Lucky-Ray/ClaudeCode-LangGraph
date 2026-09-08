"""Tests for hybrid retrieval — keyword search + RRF fusion + MemoryRetriever hybrid strategy (Batch 37)."""

from __future__ import annotations

from typing import Any

import pytest

from cc.memory.keyword import extract_entities, keyword_search
from cc.memory.ranker import rrf_fusion
from cc.memory.retrieval import Memory, MemoryRetriever
from cc.storage.embedding_cache import EmbeddingCache


class FakeVectorBackend:
    """In-memory backend with pre-populated docs and keyword search support."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}

    def save(self, doc_id, content, embedding, metadata=None):
        self.docs[doc_id] = {"content": content, "embedding": embedding, "metadata": metadata or {}}

    def search(self, query_embedding=None, k=5, scope=None, query_text=None):
        results = []
        for doc_id, data in self.docs.items():
            if scope and data["metadata"].get("scope") != scope:
                continue

            # Keyword search: match query_text in content/metadata
            if query_text:
                entities = extract_entities(query_text)
                content = data["content"].lower()
                meta_text = " ".join(str(v) for v in data["metadata"].values()).lower()
                match_count = sum(1 for e in entities if e.lower() in content or e.lower() in meta_text)
                if match_count == 0:
                    continue
                ratio = match_count / max(len(entities), 1)
                distance = 0.5 * (1.0 - ratio)
            else:
                # Vector search: fake similarity
                distance = 0.3

            results.append({
                "id": doc_id,
                "content": data["content"],
                "distance": distance,
                "metadata": data["metadata"],
            })
        return results[:k]


def _make_cache() -> EmbeddingCache:
    return EmbeddingCache(embed_fn=(lambda _: [0.1] * 384))


@pytest.fixture
def fake_backend() -> FakeVectorBackend:
    return FakeVectorBackend()


@pytest.fixture
def fake_cache() -> EmbeddingCache:
    return _make_cache()


class TestExtractEntities:
    """Test entity extraction from queries."""

    def test_filename_extraction(self):
        """Extract .py filenames from query."""
        entities = extract_entities("find the bug in resilience.py")
        assert "resilience.py" in entities

    def test_camelcase_extraction(self):
        """Extract CamelCase identifiers from query."""
        entities = extract_entities("how does MemoryRetriever work")
        assert "MemoryRetriever" in entities

    def test_snake_case_extraction(self):
        """Extract snake_case identifiers from query."""
        entities = extract_entities("where is build_scope defined")
        assert "build_scope" in entities

    def test_short_tokens_excluded(self):
        """Tokens < 3 chars excluded from keyword matching."""
        entities = extract_entities("a b cd def")
        assert "def" in entities
        # Short tokens like "a", "b", "cd" should not appear
        assert "a" not in entities
        assert "b" not in entities
        assert "cd" not in entities

    def test_mixed_query(self):
        """Mixed query extracts both filenames and identifiers."""
        entities = extract_entities("show me resilience.py and ResilientClient")
        assert "resilience.py" in entities
        assert "ResilientClient" in entities


class TestKeywordSearch:
    """Test keyword_search function."""

    def test_keyword_search_with_backend(self, fake_backend):
        """Keyword search finds documents containing query entities."""
        fake_backend.save("d1", "resilience.py implements retry logic", [0.1] * 384,
                         {"type": "project", "scope": "/p", "name": "resilience"})
        results = keyword_search("resilience.py", scope="/p", k=5, backend=fake_backend)
        assert len(results) >= 1
        assert results[0]["id"] == "d1"

    def test_keyword_search_no_backend(self):
        """Keyword search returns empty list when no backend provided."""
        results = keyword_search("test", scope="/p", k=5, backend=None)
        assert results == []

    def test_keyword_search_no_entities(self):
        """Very short query with no extractable entities returns empty."""
        fake = FakeVectorBackend()
        fake.save("d1", "content", [0.1] * 384, {"scope": "/p"})
        results = keyword_search("a b", scope="/p", k=5, backend=fake)
        # "a" and "b" are < 3 chars, no entity patterns match
        assert results == []


class TestRRFFusion:
    """Test Reciprocal Rank Fusion."""

    def test_single_list(self):
        """RRF with a single list preserves ranking."""
        results = [
            {"id": "d1", "content": "a", "distance": 0.1, "metadata": {}},
            {"id": "d2", "content": "b", "distance": 0.2, "metadata": {}},
            {"id": "d3", "content": "c", "distance": 0.3, "metadata": {}},
        ]
        fused = rrf_fusion([results])
        assert len(fused) == 3
        assert fused[0]["id"] == "d1"  # Highest rank → highest RRF score

    def test_two_lists_overlap(self):
        """Documents appearing in both lists get higher RRF score than single-list docs."""
        vector_results = [
            {"id": "d1", "content": "a", "distance": 0.1, "metadata": {}},
            {"id": "d2", "content": "b", "distance": 0.2, "metadata": {}},
            {"id": "d3", "content": "c", "distance": 0.3, "metadata": {}},
        ]
        keyword_results = [
            {"id": "d2", "content": "b", "distance": 0.3, "metadata": {}},
            {"id": "d1", "content": "a", "distance": 0.4, "metadata": {}},
        ]
        fused = rrf_fusion([vector_results, keyword_results])
        # d1 and d2 appear in both lists → higher RRF score than d3 (single list)
        d1_score = next(f["rrf_score"] for f in fused if f["id"] == "d1")
        d2_score = next(f["rrf_score"] for f in fused if f["id"] == "d2")
        d3_score = next(f["rrf_score"] for f in fused if f["id"] == "d3")
        assert d1_score > d3_score
        assert d2_score > d3_score
        # Both should have source_scores from two lists
        for item in fused:
            if item["id"] in ("d1", "d2"):
                assert len(item["source_scores"]) == 2

    def test_unique_docs_per_list(self):
        """Documents only in one list still appear in fused results."""
        list_a = [{"id": "a1", "content": "x", "distance": 0.1, "metadata": {}}]
        list_b = [{"id": "b1", "content": "y", "distance": 0.2, "metadata": {}}]
        fused = rrf_fusion([list_a, list_b])
        assert len(fused) == 2
        ids = {f["id"] for f in fused}
        assert "a1" in ids
        assert "b1" in ids

    def test_empty_lists(self):
        """Empty input lists produce empty fused result."""
        fused = rrf_fusion([[], []])
        assert fused == []

    def test_rrf_constant_k(self):
        """Higher k constant dampens rank advantage."""
        results = [
            {"id": "d1", "content": "a", "distance": 0.1, "metadata": {}},
            {"id": "d2", "content": "b", "distance": 0.5, "metadata": {}},
        ]
        fused_k10 = rrf_fusion([results], k=10)
        fused_k100 = rrf_fusion([results], k=100)
        # With higher k, the score difference between rank 0 and rank 1 is smaller
        diff_k10 = fused_k10[0]["rrf_score"] - fused_k10[1]["rrf_score"]
        diff_k100 = fused_k100[0]["rrf_score"] - fused_k100[1]["rrf_score"]
        assert diff_k10 > diff_k100


class TestHybridRetriever:
    """Test MemoryRetriever with hybrid strategy."""

    @pytest.mark.asyncio
    async def test_vector_only_strategy(self, fake_backend, fake_cache):
        """Vector-only strategy uses pure vector search."""
        fake_backend.save("d1", "auth bug fix", [0.1] * 384,
                         {"type": "project", "scope": "/p"})
        retriever = MemoryRetriever(
            vector_backend=fake_backend,
            embedding_cache=fake_cache,
            strategy="vector",
        )
        results = await retriever.retrieve(query="auth", scope="/p")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_keyword_only_strategy(self, fake_backend, fake_cache):
        """Keyword-only strategy uses keyword search."""
        fake_backend.save("d1", "resilience.py implements retry", [0.1] * 384,
                         {"type": "project", "scope": "/p", "name": "resilience"})
        retriever = MemoryRetriever(
            vector_backend=fake_backend,
            embedding_cache=fake_cache,
            strategy="keyword",
        )
        results = await retriever.retrieve(query="resilience.py", scope="/p")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_hybrid_strategy(self, fake_backend, fake_cache):
        """Hybrid strategy combines vector + keyword → RRF fusion."""
        fake_backend.save("d1", "resilience.py implements retry", [0.1] * 384,
                         {"type": "project", "scope": "/p", "name": "resilience"})
        fake_backend.save("d2", "retry logic with exponential backoff", [0.1] * 384,
                         {"type": "project", "scope": "/p"})
        retriever = MemoryRetriever(
            vector_backend=fake_backend,
            embedding_cache=fake_cache,
            strategy="hybrid",
        )
        results = await retriever.retrieve(query="resilience.py retry", scope="/p")
        # Hybrid should find both documents
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_strategy_override(self, fake_backend, fake_cache):
        """Strategy can be overridden per retrieve() call."""
        retriever = MemoryRetriever(
            vector_backend=fake_backend,
            embedding_cache=fake_cache,
            strategy="vector",
        )
        # Override to keyword for this call
        fake_backend.save("d1", "test.py", [0.1] * 384,
                         {"type": "project", "scope": "/p"})
        results = await retriever.retrieve(
            query="test.py", scope="/p", strategy="keyword",
        )
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_filename_exact_match_hybrid(self, fake_backend, fake_cache):
        """Hybrid: filename query hits keyword path for exact match."""
        fake_backend.save("d1", "resilience.py implements retry", [0.1] * 384,
                         {"type": "project", "scope": "/p", "name": "resilience"})
        fake_backend.save("d2", "retry logic", [0.1] * 384,
                         {"type": "project", "scope": "/p"})
        retriever = MemoryRetriever(
            vector_backend=fake_backend,
            embedding_cache=fake_cache,
            strategy="hybrid",
        )
        results = await retriever.retrieve(query="resilience.py", scope="/p")
        # The exact filename should rank highly via keyword matching
        found_ids = {m.id for m in results}
        assert "d1" in found_ids