from __future__ import annotations

import pytest

from cc.tools.path_guard import resolve_workspace_path


def test_allows_workspace_file(tmp_path) -> None:
    target = tmp_path / "allowed.txt"
    target.write_text("ok", encoding="utf-8")

    result = resolve_workspace_path(str(target), workspace_root=tmp_path, mode="read")

    assert result.allowed is True
    assert result.path == target.resolve()


def test_denies_parent_escape(tmp_path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    result = resolve_workspace_path(str(outside), workspace_root=tmp_path, mode="read")

    assert result.allowed is False
    assert "outside" in (result.reason or "")


def test_denies_symlink_escape(tmp_path) -> None:
    outside_dir = tmp_path.parent / "outside-link-target"
    outside_dir.mkdir(exist_ok=True)
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(outside_file)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    result = resolve_workspace_path(str(link), workspace_root=tmp_path, mode="read")

    assert result.allowed is False


def test_write_new_file_resolves_parent(tmp_path) -> None:
    result = resolve_workspace_path("nested/new.txt", workspace_root=tmp_path, mode="write")

    assert result.allowed is True
    assert result.path == (tmp_path / "nested" / "new.txt").resolve(strict=False)


def test_denies_secret_bearing_env_file(tmp_path) -> None:
    target = tmp_path / ".env"
    target.write_text("API_KEY=secret", encoding="utf-8")

    result = resolve_workspace_path(str(target), workspace_root=tmp_path, mode="read")

    assert result.allowed is False
    assert "secret-bearing" in (result.reason or "")


def test_safe_write_root_limits_writes(tmp_path, monkeypatch) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("CC_WRITE_SAFE_ROOT", str(allowed))

    denied = resolve_workspace_path("other/file.txt", workspace_root=tmp_path, mode="write")
    permitted = resolve_workspace_path(str(allowed / "file.txt"), workspace_root=tmp_path, mode="write")

    assert denied.allowed is False
    assert "CC_WRITE_SAFE_ROOT" in (denied.reason or "")
    assert permitted.allowed is True
