"""RRF fusion — Reciprocal Rank Fusion for combining vector + keyword search results.

RRF formula: score(doc) = sum(1 / (k + rank_i)) for each ranking list i
where k=60 (default constant that dampens the impact of high ranks).

This module fuses results from multiple retrieval paths (vector similarity,
keyword matching) into a single ranked list, giving both signals equal weight.

Also provides apply_decay() for time-based score adjustment (Batch 39).
"""
from __future__ import annotations

import logging
from typing import Any

from cc.memory.decay import decay_factor

logger = logging.getLogger(__name__)


def rrf_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion — combine multiple ranked result lists.

    Args:
        result_lists: List of ranked result lists (each sorted by relevance).
            Each result must have an "id" key for deduplication.
        k: RRF constant (default 60). Higher k dampens the advantage of top ranks.

    Returns:
        Single fused list sorted by RRF score (descending), with each item
        containing: id, content, metadata, rrf_score, source_scores.

    Example:
        vector_results = [{"id": "d1", "distance": 0.2, ...}, {"id": "d2", ...}]
        keyword_results = [{"id": "d2", "distance": 0.3, ...}, {"id": "d1", ...}]
        fused = rrf_fusion([vector_results, keyword_results])
        # d2 appears in both → higher RRF score → ranked first
    """
    rrf_scores: dict[str, float] = {}
    # Track best content/metadata/distance per doc across all lists
    best_data: dict[str, dict[str, Any]] = {}
    source_scores: dict[str, dict[str, float]] = {}

    for list_idx, results in enumerate(result_lists):
        for rank, item in enumerate(results):
            doc_id = item.get("id", "")
            if not doc_id:
                continue

            # RRF score contribution
            contribution = 1.0 / (k + rank + 1)  # rank is 0-indexed
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + contribution

            # Track source scores
            if doc_id not in source_scores:
                source_scores[doc_id] = {}
            distance = item.get("distance", 0.5)
            similarity = 1.0 - distance
            source_scores[doc_id][f"list_{list_idx}"] = similarity

            # Keep best content/metadata (prefer lower distance / higher similarity)
            if doc_id not in best_data or distance < best_data[doc_id].get("distance", 1.0):
                best_data[doc_id] = {
                    "id": doc_id,
                    "content": item.get("content", ""),
                    "metadata": item.get("metadata", {}),
                    "scope": item.get("scope", ""),
                    "distance": distance,
                }

    # Build fused results sorted by RRF score (descending)
    fused = []
    for doc_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        data = best_data.get(doc_id, {"id": doc_id, "content": "", "metadata": {}, "scope": "", "distance": 0.5})
        fused.append({
            "id": doc_id,
            "content": data["content"],
            "scope": data.get("scope", ""),
            "distance": data.get("distance", 0.5),
            "metadata": data.get("metadata", {}),
            "rrf_score": score,
            "source_scores": source_scores.get(doc_id, {}),
        })

    return fused


def apply_decay(
    results: list[dict[str, Any]],
    decay_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Apply time decay factor to search result scores.

    For each result, compute decay_factor from metadata.last_used_at
    and multiply it into the distance (increase distance = decrease relevance).

    final_distance = original_distance + (1.0 - decay_factor) * decay_weight

    This ensures old memories rank lower than fresh ones, without
    completely suppressing them (decay_factor never reaches 0).

    Args:
        results: Search result list with id, content, distance, metadata.
        decay_enabled: If False, skip decay (return results unchanged).

    Returns:
        Results with adjusted distances, sorted by new distance (ascending).
    """
    if not decay_enabled:
        return sorted(results, key=lambda r: r.get("distance", 0.5))

    for r in results:
        metadata = r.get("metadata", {})
        mtype = metadata.get("type", "project")
        last_used = metadata.get("last_used_at")

        if last_used is None:
            continue

        df = decay_factor(last_used, mtype)

        # Blend decay into distance: increase distance proportional to staleness
        # decay_weight controls how much decay affects ranking
        decay_weight = 0.4  # 40% weight for time factor
        original_distance = r.get("distance", 0.5)
        adjusted = original_distance + decay_weight * (1.0 - df)
        r["distance"] = adjusted
        r["decay_factor"] = df

    return sorted(results, key=lambda r: r.get("distance", 0.5))