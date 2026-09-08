"""Budget controls for agentic RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RagBudget:
    """Item/hop/token budget for RAG retrieval."""

    max_hops: int = 2
    max_items: int = 10
    max_tokens: int = 1500

    @classmethod
    def from_config(cls, cfg: Any) -> RagBudget:
        return cls(
            max_hops=max(1, int(getattr(cfg, "rag_max_hops", 2) or 2)),
            max_items=max(1, int(getattr(cfg, "rag_memory_k", 5) or 5)),
            max_tokens=max(1, int(getattr(cfg, "rag_evidence_max_tokens", getattr(cfg, "rag_memory_max_tokens", 1500)) or 1500)),
        )


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


def trim_evidence_items(items: list[Any], max_tokens: int) -> tuple[list[Any], bool]:
    """Trim evidence items to a rough token budget."""
    selected: list[Any] = []
    used = 0
    for item in items:
        snippet = str(getattr(item, "snippet", ""))
        cost = estimate_tokens(snippet)
        if selected and used + cost > max_tokens:
            return selected, True
        selected.append(item)
        used += cost
        if used >= max_tokens:
            return selected, len(selected) < len(items)
    return selected, False
