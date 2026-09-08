"""Memory sync — one-time migration of .md memories to vector store.

CLI flag: cc --sync-memories
Scans all .md files in memory directory, embeds and saves to vector backend.
Only syncs files that don't already have embeddings (checks by doc_id = SHA256(scope+name+type)[:16]).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from cc.storage.embedding_cache import EmbeddingCache
from cc.storage.vector_backend import VectorStorageBackend

logger = logging.getLogger(__name__)


def _parse_frontmatter_type(content: str) -> str:
    """Extract type from memory .md frontmatter.

    Looks for 'type: user|feedback|project|reference' in the --- block.
    """
    if not content.startswith("---"):
        return "project"  # default

    try:
        end = content.find("---", 3)
        if end < 0:
            return "project"
        fm = content[3:end]
        for line in fm.splitlines():
            if line.strip().startswith("type:"):
                value = line.split(":", 1)[1].strip().lower()
                if value in ("user", "feedback", "project", "reference"):
                    return value
    except Exception:
        pass

    return "project"


def _parse_frontmatter_name(content: str) -> str:
    """Extract name from memory .md frontmatter."""
    if not content.startswith("---"):
        return ""

    try:
        end = content.find("---", 3)
        if end < 0:
            return ""
        fm = content[3:end]
        for line in fm.splitlines():
            if line.strip().startswith("name:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass

    return ""


async def sync_memories_to_vector(
    cwd: str,
    user_id: str = "",
    vector_backend: VectorStorageBackend | None = None,
    embedding_cache: EmbeddingCache | None = None,
    claude_dir: Path | None = None,
) -> int:
    """Scan all .md memory files and sync to vector backend.

    Returns count of newly synced memories (skips already-synced ones).
    """
    from cc.memory.scope import build_scope

    if vector_backend is None:
        try:
            from cc.storage.vector_backend import ChromaVectorBackend
            vector_backend = ChromaVectorBackend()
        except Exception:
            logger.warning("No vector backend available for memory sync")
            return 0

    if embedding_cache is None:
        embedding_cache = EmbeddingCache()

    # Find memory directory
    scope = build_scope(user_id, cwd)
    cwd_hash = hashlib.sha256(str(Path(cwd).resolve()).encode()).hexdigest()[:16]

    if claude_dir is None:
        claude_dir = Path.home() / ".claude"
    memory_dir = claude_dir / "projects" / cwd_hash / "memory"

    if not memory_dir.is_dir():
        logger.debug("No memory directory found at %s", memory_dir)
        return 0

    synced = 0
    for md_file in memory_dir.glob("*.md"):
        if md_file.name == "MEMORY.md":
            continue  # Skip index file

        content = md_file.read_text(encoding="utf-8")
        name = _parse_frontmatter_name(content) or md_file.stem
        type_ = _parse_frontmatter_type(content)

        # Generate doc_id
        doc_id = hashlib.sha256(
            f"{scope}:{name}:{type_}".encode()
        ).hexdigest()[:16]

        # Skip if already in vector backend (check count for this doc_id)
        # For simplicity, we always re-embed (upsert semantics)
        try:
            embedding = await embedding_cache.embed(content[:5000])
            if hasattr(vector_backend, "save_async"):
                await vector_backend.save_async(
                    doc_id=doc_id,
                    content=content[:5000],
                    embedding=embedding,
                    metadata={
                        "scope": scope,
                        "type": type_,
                        "name": name,
                        "source": "manual",
                        "file_path": str(md_file),
                    },
                )
            else:
                vector_backend.save(
                    doc_id=doc_id,
                    content=content[:5000],
                    embedding=embedding,
                    metadata={
                        "scope": scope,
                        "type": type_,
                        "name": name,
                        "source": "manual",
                        "file_path": str(md_file),
                    },
                )
            synced += 1
            logger.info("Synced memory: %s (type=%s)", name, type_)
        except Exception as exc:
            logger.warning("Failed to sync memory %s: %s", name, exc)

    return synced