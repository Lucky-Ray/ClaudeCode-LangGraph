"""Hash utilities for prompt cache invalidation.

Two hash strategies:
  - **content_hash**: SHA256 of the actual text content. Used for static sections
    that are assembled from code constants (never change unless code changes).
  - **file_hash**: Fast mtime+size fingerprint of CLAUDE.md and related files.
    Avoids reading file contents on every turn — stat() is ~100x faster.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_content_hash(*sections: str) -> str:
    """SHA256 of concatenated section texts, truncated to 16 hex chars.

    Stable across runs for the same input — used as a cache key suffix.
    """
    combined = "\x00".join(sections)  # null separator prevents collision
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def compute_file_hash(paths: list[Path]) -> str:
    """Fast fingerprint of file list based on mtime + size (no content read).

    Returns a 16-hex-char hash. If any file is missing, its entry contributes
    "missing" to the hash so the result differs from "file exists but empty".
    """
    parts: list[str] = []
    for p in sorted(paths):
        try:
            st = p.stat()
            parts.append(f"{p}:{st.st_mtime_ns}:{st.st_size}")
        except (OSError, FileNotFoundError):
            parts.append(f"{p}:missing")
    combined = "|".join(parts)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def collect_claude_md_paths(cwd: str) -> list[Path]:
    """Collect all CLAUDE.md-related file paths for hash computation.

    Mirrors the search order in cc.prompts.claudemd.load_claude_md() without
    actually reading the files. Used to compute file_hash for cache invalidation.
    """
    paths: list[Path] = []

    # User global
    user_global = Path.home() / ".claude" / "CLAUDE.md"
    if user_global.is_file():
        paths.append(user_global)

    # Walk from cwd upward
    current = Path(cwd).resolve()
    ancestors: list[Path] = []
    while True:
        ancestors.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent

    for ancestor in reversed(ancestors):
        for candidate in [
            ancestor / "CLAUDE.md",
            ancestor / ".claude" / "CLAUDE.md",
        ]:
            if candidate.is_file() and candidate != user_global:
                paths.append(candidate)

        rules_dir = ancestor / ".claude" / "rules"
        if rules_dir.is_dir():
            for rule_file in sorted(rules_dir.glob("*.md")):
                if rule_file.is_file():
                    paths.append(rule_file)

    # CLAUDE.local.md in cwd
    local_md = Path(cwd) / "CLAUDE.local.md"
    if local_md.is_file():
        paths.append(local_md)

    return paths
