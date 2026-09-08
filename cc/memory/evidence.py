"""RAG evidence pack models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvidenceItem:
    """A compact citation-like item produced by RAG retrieval."""

    source: str
    score: float
    snippet: str
    scope: str = ""
    evidence_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvidenceItem:
        return cls(
            evidence_id=str(data.get("evidence_id", "")),
            source=str(data.get("source", "")),
            score=float(data.get("score", 0.0) or 0.0),
            snippet=str(data.get("snippet", "")),
            scope=str(data.get("scope", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )


@dataclass
class EvidencePack:
    """Structured evidence returned by RAG tools and written to audit."""

    items: list[EvidenceItem] = field(default_factory=list)
    hops: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "hops": list(self.hops),
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvidencePack:
        return cls(
            items=[
                EvidenceItem.from_dict(item)
                for item in data.get("items", [])
                if isinstance(item, dict)
            ],
            hops=[dict(item) for item in data.get("hops", []) if isinstance(item, dict)],
            truncated=bool(data.get("truncated", False)),
        )


def evidence_from_memories(memories: list[Any], *, max_snippet_chars: int = 500) -> list[EvidenceItem]:
    """Convert Memory-like objects into evidence items."""
    items: list[EvidenceItem] = []
    for idx, memory in enumerate(memories):
        content = str(getattr(memory, "content", ""))
        snippet = content[:max_snippet_chars]
        metadata = dict(getattr(memory, "metadata", {}) or {})
        source = str(metadata.get("source") or metadata.get("type") or getattr(memory, "type", "memory"))
        items.append(EvidenceItem(
            evidence_id=str(getattr(memory, "id", "") or f"evidence-{idx + 1}"),
            source=source,
            score=float(getattr(memory, "score", 0.0) or 0.0),
            snippet=snippet,
            scope=str(getattr(memory, "scope", "") or metadata.get("scope", "")),
            metadata=metadata,
        ))
    return items
