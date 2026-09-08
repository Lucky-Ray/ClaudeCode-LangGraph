"""Deterministic RAG query planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RagScope = Literal["memory", "code", "reference"]


@dataclass
class RagQueryPlan:
    """Plan for agentic RAG retrieval."""

    original_query: str
    scopes: list[RagScope] = field(default_factory=lambda: ["memory"])
    memory_types: list[str] = field(default_factory=list)
    query_terms: list[str] = field(default_factory=list)
    max_hops: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RagQueryPlan:
        scopes = [scope for scope in data.get("scopes", ["memory"]) if scope in {"memory", "code", "reference"}]
        return cls(
            original_query=str(data.get("original_query", "")),
            scopes=scopes or ["memory"],  # type: ignore[arg-type]
            memory_types=[str(item) for item in data.get("memory_types", [])],
            query_terms=[str(item) for item in data.get("query_terms", [])],
            max_hops=int(data.get("max_hops", 1) or 1),
        )


def plan_rag_query(query: str, *, max_hops: int = 1) -> RagQueryPlan:
    """Build a deterministic retrieval plan from the user query."""
    lowered = query.lower()
    scopes: list[RagScope] = ["memory"]
    memory_types: list[str] = []

    if any(term in lowered for term in ("code", "function", "class", "file", "traceback", "test")):
        scopes.append("code")
        memory_types.extend(["turn", "compact_summary", "project"])
    if any(term in lowered for term in ("doc", "reference", "rule", "policy", "design")):
        scopes.append("reference")
        memory_types.append("reference")
    if any(term in lowered for term in ("remember", "preference", "user")):
        memory_types.extend(["memory", "user"])

    if not memory_types:
        memory_types = ["project", "reference", "turn", "compact_summary", "memory"]

    return RagQueryPlan(
        original_query=query,
        scopes=list(dict.fromkeys(scopes)),
        memory_types=list(dict.fromkeys(memory_types)),
        query_terms=_extract_terms(query),
        max_hops=max(1, max_hops),
    )


def _extract_terms(query: str) -> list[str]:
    terms: list[str] = []
    for raw in query.replace("/", " ").replace("\\", " ").replace(".", " ").split():
        term = raw.strip(",:;()[]{}'\"`")
        if len(term) >= 3 and term.lower() not in {"the", "and", "for", "with"}:
            terms.append(term)
    return list(dict.fromkeys(terms))[:8]
