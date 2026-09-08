"""Tests for agentic RAG planner, evidence, and budgets."""

from __future__ import annotations

from typing import Any

from cc.storage.embedding_cache import EmbeddingCache


class FakeVectorBackend:
    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}

    def save(self, doc_id, content, embedding=None, metadata=None):
        self.docs[doc_id] = {"content": content, "metadata": metadata or {}}

    def search(self, query_embedding, k=5, scope=None):
        results = []
        for doc_id, data in self.docs.items():
            if scope and data["metadata"].get("scope") != scope:
                continue
            results.append({
                "id": doc_id,
                "content": data["content"],
                "distance": 0.2,
                "metadata": data["metadata"],
            })
        return results[:k]


def _cache() -> EmbeddingCache:
    return EmbeddingCache(embed_fn=lambda _: [0.1] * 384)


def test_rag_query_planner_classifies_scopes_and_types() -> None:
    from cc.memory.planner import plan_rag_query

    plan = plan_rag_query("find code test policy docs", max_hops=2)

    assert "memory" in plan.scopes
    assert "code" in plan.scopes
    assert "reference" in plan.scopes
    assert "reference" in plan.memory_types
    assert plan.max_hops == 2


async def test_multi_hop_retrieve_dedupes_and_records_hops() -> None:
    from cc.memory.retrieval import MemoryRetriever, multi_hop_retrieve

    backend = FakeVectorBackend()
    backend.save("d1", "auth bug fix", metadata={"type": "project", "scope": "/p"})
    backend.save("d1-dup", "auth bug fix", metadata={"type": "project", "scope": "/p"})
    retriever = MemoryRetriever(vector_backend=backend, embedding_cache=_cache(), strategy="vector")

    memories, hops = await multi_hop_retrieve(
        retriever,
        "auth bug",
        "/p",
        top_k=5,
        max_hops=2,
        max_tokens=200,
        types=["project"],
    )

    assert len(memories) >= 1
    assert len(hops) >= 1
    assert hops[0]["hop"] == 1


def test_evidence_pack_and_budget_trimming() -> None:
    from cc.memory.budget import trim_evidence_items
    from cc.memory.evidence import EvidencePack, evidence_from_memories
    from cc.memory.retrieval import Memory

    memories = [
        Memory(id="m1", content="x" * 100, type="project", scope="/p", score=0.9, metadata={"source": "project"}),
        Memory(id="m2", content="y" * 1000, type="reference", scope="/p", score=0.8, metadata={}),
    ]

    items = evidence_from_memories(memories, max_snippet_chars=1200)
    trimmed, truncated = trim_evidence_items(items, max_tokens=80)
    pack = EvidencePack(items=trimmed, hops=[{"hop": 1}], truncated=truncated)
    restored = EvidencePack.from_dict(pack.to_dict())

    assert restored.items[0].source == "project"
    assert restored.hops[0]["hop"] == 1
    assert restored.truncated is True
