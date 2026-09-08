"""Artifact storage helpers for large tool outputs.

Artifacts are stored as text files under a configured store directory and are
addressed by opaque artifact IDs. Public readers must go through
``resolve_artifact_path`` so path traversal cannot escape the store.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ARTIFACT_URI_PREFIX = "artifact://"
_ARTIFACT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    uri: str
    path: str
    size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactReadResult:
    artifact_id: str
    uri: str
    offset: int
    limit: int
    size_bytes: int
    content: str
    next_offset: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def __str__(self) -> str:
        if self.next_offset is None:
            return self.content
        return (
            f"{self.content}\n\n"
            f"... artifact truncated at offset {self.next_offset}; "
            f"use offset={self.next_offset} to continue"
        )

    def startswith(self, prefix: str) -> bool:
        return str(self).startswith(prefix)

    def __contains__(self, item: object) -> bool:
        return str(item) in str(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return str(self) == other
        if isinstance(other, ArtifactReadResult):
            return self.to_dict() == other.to_dict()
        return False


def get_artifact_store_dir(store_dir: str | Path | None = None) -> Path:
    """Return the artifact store directory, creating it if needed."""
    if store_dir is None:
        try:
            from cc.config import get_config

            configured = get_config().tool_artifact_dir
        except Exception:
            configured = ""
        store_dir = configured or (Path.home() / ".cc" / "artifacts")
    path = Path(store_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_artifact_id(artifact_id_or_uri: str) -> str:
    """Extract and validate an artifact ID from an ID or artifact:// URI."""
    artifact_id = artifact_id_or_uri.strip()
    if artifact_id.startswith(ARTIFACT_URI_PREFIX):
        artifact_id = artifact_id[len(ARTIFACT_URI_PREFIX):]
    if not _ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise ValueError("Invalid artifact_id")
    return artifact_id


def resolve_artifact_path(artifact_id_or_uri: str, store_dir: str | Path | None = None) -> Path:
    """Resolve an artifact ID to a path under the store directory."""
    artifact_id = normalize_artifact_id(artifact_id_or_uri)
    base = get_artifact_store_dir(store_dir)
    path = (base / artifact_id).resolve()
    if path.parent != base:
        raise ValueError("Artifact path escapes store")
    return path


def write_text_artifact(
    content: str,
    *,
    store_dir: str | Path | None = None,
    label: str = "tool-result",
) -> ArtifactRef:
    """Persist content and return a stable artifact reference."""
    data = content.encode("utf-8", errors="replace")
    digest = hashlib.sha256(data).hexdigest()[:16]
    timestamp = int(time.time() * 1000)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "artifact"
    artifact_id = f"{safe_label}-{timestamp}-{digest}.txt"
    path = resolve_artifact_path(artifact_id, store_dir)
    path.write_bytes(data)
    return ArtifactRef(
        artifact_id=artifact_id,
        uri=f"{ARTIFACT_URI_PREFIX}{artifact_id}",
        path=str(path),
        size_bytes=len(data),
    )


def read_text_artifact(
    artifact_id_or_uri: str,
    *,
    offset: int = 0,
    limit: int = 20_000,
    store_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> ArtifactReadResult:
    """Read a bounded text slice from an artifact."""
    artifact_id = normalize_artifact_id(artifact_id_or_uri)
    path = resolve_artifact_path(artifact_id, store_dir or base_dir)
    if not path.is_file():
        raise FileNotFoundError(artifact_id)

    data = path.read_text(encoding="utf-8", errors="replace")
    safe_offset = max(0, offset)
    safe_limit = max(1, min(limit, 100_000))
    content = data[safe_offset:safe_offset + safe_limit]
    next_offset = safe_offset + len(content)
    if next_offset >= len(data):
        next_offset = None
    return ArtifactReadResult(
        artifact_id=artifact_id,
        uri=f"{ARTIFACT_URI_PREFIX}{artifact_id}",
        offset=safe_offset,
        limit=safe_limit,
        size_bytes=path.stat().st_size,
        content=content,
        next_offset=next_offset,
    )
def store_text_artifact(
    content: str,
    *,
    base_dir: str | Path | None = None,
    suffix: str = ".txt",
) -> ArtifactRef:
    """Backward-compatible wrapper for older artifact writers."""
    label = suffix.removeprefix(".") if suffix and suffix != ".txt" else "artifact"
    return write_text_artifact(content, store_dir=base_dir, label=label)


def serialize_output_artifact(artifact: ArtifactRef | None) -> dict[str, object] | None:
    """Convert artifact metadata into JSON-safe audit/span data."""
    if artifact is None:
        return None
    return artifact.to_dict()


def externalize_text_if_large(
    content: str,
    *,
    threshold_bytes: int,
    preview_chars: int | None = None,
    base_dir: str | Path | None = None,
    middle_out: bool = True,
) -> tuple[str, ArtifactRef | None]:
    """Store content externally when it exceeds threshold_bytes."""
    size_bytes = len(content.encode("utf-8"))
    if size_bytes <= threshold_bytes:
        return content, None
    artifact = write_text_artifact(content, store_dir=base_dir, label="tool-result")
    preview_len = preview_chars or max(threshold_bytes // 4, 1)
    preview = _middle_out_preview(content, preview_len) if middle_out else content[:preview_len]
    rendered = persist_and_summarize_message(
        preview=preview,
        artifact=artifact,
        total_chars=len(content),
    )
    return rendered, artifact


def _middle_out_preview(content: str, preview_chars: int) -> str:
    """AutoGPT-style preview: keep head and tail, omit the middle."""
    if len(content) <= preview_chars:
        return content
    head_len = max(preview_chars // 2, 1)
    tail_len = max(preview_chars - head_len, 1)
    omitted = max(len(content) - head_len - tail_len, 0)
    return (
        f"{content[:head_len]}\n\n"
        f"... [{omitted:,} chars omitted] ...\n\n"
        f"{content[-tail_len:]}"
    )


def persist_and_summarize_message(
    *,
    preview: str,
    artifact: ArtifactRef,
    total_chars: int,
) -> str:
    """Render AutoGPT-style pointer text for externalized tool output."""
    return (
        f"{preview}\n\n"
        f"Full output ({total_chars:,} chars) saved to {artifact.uri} "
        f"({artifact.size_bytes:,} bytes).\n"
        "Use ArtifactRead with artifact_id, offset, and limit to read any section."
    )
