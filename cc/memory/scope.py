"""Memory scope — multi-layer scope with user isolation for multi-tenant deployments.

Scope format: "/{user_id}/{project_hash}"
  - user_id="" → "/{project_hash}" (single-user mode, backward compatible)
  - user_id="alice" → "/alice/{project_hash}"

Scope is used for:
  - Vector storage filtering (prefix match)
  - Memory isolation (alice can't see bob's memories)
  - Multi-layer retrieval (project → user → global)

CLI mode: cfg.user_id from CC_USER_ID env var (default "" = single-user)
Server mode: X-User-Id header → ExecutionContext.user_id
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScopeParts:
    """Decomposed scope string."""

    user_id: str         # May be empty string for single-user mode
    project_hash: str    # cwd SHA256[:16]
    raw: str             # "/{user_id}/{project_hash}" or "/{project_hash}"


def build_scope(user_id: str, cwd: str) -> str:
    """Construct scope string.

    user_id="" → "/{project_hash}"          (single-user mode, backward compatible)
    user_id="alice" → "/alice/{project_hash}"
    """
    project_hash = hashlib.sha256(str(Path(cwd).resolve()).encode()).hexdigest()[:16]
    if not user_id:
        return f"/{project_hash}"
    return f"/{user_id}/{project_hash}"


def parse_scope(scope: str) -> ScopeParts:
    """Parse scope string into components.

    "/f8a3b2c1" → ScopeParts(user_id="", project_hash="f8a3b2c1", raw="/f8a3b2c1")
    "/alice/f8a3b2c1" → ScopeParts(user_id="alice", project_hash="f8a3b2c1", raw="/alice/f8a3b2c1")
    """
    parts = scope.strip("/").split("/")
    if len(parts) == 1:
        return ScopeParts(user_id="", project_hash=parts[0], raw=scope)
    return ScopeParts(user_id=parts[0], project_hash=parts[1], raw=scope)


def match_prefix(scope: str, query_scope: str) -> bool:
    """Check if query_scope covers scope (prefix match).

    query="/alice" → matches "/alice/proj1", "/alice/proj2"
    query="/alice/proj1" → only matches "/alice/proj1"
    query="/" → matches everything
    """
    if query_scope == "/":
        return True
    return scope == query_scope or scope.startswith(query_scope.rstrip("/") + "/")


def scope_layers(scope: str) -> list[str]:
    """Decompose scope into hierarchical prefix list for multi-layer retrieval.

    "/alice/proj1" → ["/alice/proj1", "/alice", "/"]
    "/proj1" → ["/proj1", "/"]
    Used for: global → user → project priority merge.
    """
    parts = scope.strip("/").split("/")
    layers = []
    for i in range(len(parts), 0, -1):
        layers.append("/" + "/".join(parts[:i]))
    layers.append("/")
    return layers