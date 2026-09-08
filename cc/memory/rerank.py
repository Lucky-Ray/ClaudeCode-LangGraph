"""Cross-encoder reranking — lightweight reranking for improved retrieval precision.

Uses cross-encoder/ms-marco-MiniLM-L-6-v2 (~80MB) to rerank top-K vector
results before final selection. Cross-encoder scores are more accurate than
bi-encoder cosine similarity because they jointly encode (query, document).

Pipeline: vector top-20 → cross-encoder rerank → final top-5

Opt-in via config: rag_use_rerank=True (default False to avoid latency).
Adds ~50-100ms per retrieval call on CPU, <20ms with GPU.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Cross-encoder reranker using sentence-transformers model.

    Usage:
        reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        reranked = reranker.rerank(query="auth bug", documents=[...], top_k=5)

    Falls back gracefully when sentence-transformers is not installed.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self._model_name = model_name
        self._model = None
        self._available = False
        self._load_model()

    def _load_model(self) -> None:
        """Try to load cross-encoder model; mark unavailable on failure."""
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
            self._available = True
            logger.info("Loaded cross-encoder model: %s", self._model_name)
        except ImportError:
            logger.debug("sentence-transformers not installed — reranking disabled")
            self._model = None
            self._available = False
        except Exception as exc:
            logger.warning("Failed to load cross-encoder model: %s", exc)
            self._model = None
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Rerank documents using cross-encoder scoring.

        Args:
            query: Natural language query.
            documents: Candidate documents with "content" field.
            top_k: Number of documents to return after reranking.

        Returns:
            Documents sorted by cross-encoder score (descending), with
            "rerank_score" field added. Falls back to original order
            when model unavailable.
        """
        if not self._available or self._model is None or not documents:
            # Fallback: return original order with no rerank_score
            return documents[:top_k]

        # Build (query, doc_content) pairs for cross-encoder
        pairs = [(query, doc.get("content", "")) for doc in documents]

        try:
            scores = self._model.predict(pairs)
        except Exception as exc:
            logger.warning("Cross-encoder predict failed: %s", exc)
            return documents[:top_k]

        # Sort by score (descending) and take top_k
        scored_docs = []
        for i, (doc, score) in enumerate(zip(documents, scores)):
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = float(score)
            scored_docs.append(doc_copy)

        scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        return scored_docs[:top_k]


def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    top_k: int = 5,
    use_rerank: bool = False,
) -> list[dict[str, Any]]:
    """Convenience function: optionally rerank search results.

    When use_rerank=False, returns results unchanged (no latency overhead).
    When use_rerank=True, loads cross-encoder and reranks.

    Args:
        query: Natural language query.
        results: Vector search results with content field.
        top_k: Final number of results.
        use_rerank: Whether to apply reranking.

    Returns:
        Results (reranked or unchanged) limited to top_k.
    """
    if not use_rerank or not results:
        return results[:top_k]

    reranker = CrossEncoderReranker()
    if not reranker.available:
        logger.debug("Cross-encoder unavailable — skipping rerank")
        return results[:top_k]

    return reranker.rerank(query, results, top_k)