"""Workspace path guard for file tools."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PathMode = Literal["read", "write", "edit"]

_SECRET_BASENAMES = {
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.test",
    ".env.staging",
    ".envrc",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".pgpass",
    ".git-credentials",
}

_SENSITIVE_WRITE_PREFIXES = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
)


@dataclass(frozen=True)
class PathGuardResult:
    allowed: bool
    path: Path | None = None
    reason: str | None = None
    root: Path | None = None


def resolve_workspace_path(
    file_path: str,
    *,
    workspace_root: str | Path | None = None,
    mode: PathMode = "read",
) -> PathGuardResult:
    """Resolve and validate that file_path stays inside workspace_root.

    Symlink escapes are blocked by resolving the existing file for reads/edits,
    and by resolving the parent directory for writes.
    """
    if not file_path:
        return PathGuardResult(False, reason="file_path is required")

    root = _workspace_root(workspace_root)
    raw_path = Path(file_path).expanduser()
    candidate = raw_path if raw_path.is_absolute() else root / raw_path

    try:
        if mode == "write" and not candidate.exists():
            parent = candidate.parent
            resolved_parent = parent.resolve(strict=True) if parent.exists() else parent.resolve(strict=False)
            resolved_path = resolved_parent / candidate.name
        else:
            resolved_path = candidate.resolve(strict=False)
    except OSError as exc:
        return PathGuardResult(False, reason=f"path resolution failed: {exc}", root=root)

    try:
        resolved_path.relative_to(root)
    except ValueError:
        return PathGuardResult(
            False,
            path=resolved_path,
            root=root,
            reason=f"path denied by workspace guard: {resolved_path} is outside {root}",
        )

    sensitive_reason = _sensitive_path_reason(resolved_path, mode)
    if sensitive_reason:
        return PathGuardResult(False, path=resolved_path, root=root, reason=sensitive_reason)

    safe_root_reason = _safe_write_root_reason(resolved_path, mode)
    if safe_root_reason:
        return PathGuardResult(False, path=resolved_path, root=root, reason=safe_root_reason)

    return PathGuardResult(True, path=resolved_path, root=root)


def _workspace_root(workspace_root: str | Path | None) -> Path:
    raw = workspace_root or os.environ.get("CC_WORKSPACE_ROOT") or os.environ.get("CC_SERVER_CWD") or Path.cwd()
    return Path(raw).expanduser().resolve(strict=False)


def _sensitive_path_reason(path: Path, mode: PathMode) -> str | None:
    if path.name in _SECRET_BASENAMES:
        return (
            f"path denied by workspace guard: {path.name} is a secret-bearing "
            "configuration file; use an example file or redact values instead"
        )
    if mode in {"write", "edit"}:
        home = Path.home().expanduser().resolve(strict=False)
        for prefix in _SENSITIVE_WRITE_PREFIXES:
            sensitive_root = (home / prefix).resolve(strict=False)
            try:
                path.relative_to(sensitive_root)
            except ValueError:
                continue
            return (
                f"path denied by workspace guard: writes under {sensitive_root} "
                "may affect credentials or host security state"
            )
    return None


def _safe_write_root_reason(path: Path, mode: PathMode) -> str | None:
    if mode not in {"write", "edit"}:
        return None
    raw = os.environ.get("CC_WRITE_SAFE_ROOT", "")
    if not raw.strip():
        return None
    roots = [
        Path(item).expanduser().resolve(strict=False)
        for item in raw.split(os.pathsep)
        if item.strip()
    ]
    for root in roots:
        try:
            path.relative_to(root)
            return None
        except ValueError:
            continue
    return "path denied by workspace guard: path is outside CC_WRITE_SAFE_ROOT"
