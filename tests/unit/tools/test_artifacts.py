"""Tests for local artifact storage."""

from __future__ import annotations

import pytest

from cc.tools.artifacts import (
    normalize_artifact_id,
    read_text_artifact,
    resolve_artifact_path,
    write_text_artifact,
)


def test_write_and_read_text_artifact(tmp_path):
    ref = write_text_artifact("abcdef", store_dir=tmp_path, label="tool")

    assert ref.uri.startswith("artifact://")
    chunk = read_text_artifact(ref.uri, offset=2, limit=3, store_dir=tmp_path)
    assert chunk.content == "cde"
    assert chunk.next_offset == 5
    assert chunk.size_bytes == 6


def test_read_artifact_reports_end(tmp_path):
    ref = write_text_artifact("abc", store_dir=tmp_path, label="tool")

    chunk = read_text_artifact(ref.artifact_id, offset=0, limit=10, store_dir=tmp_path)
    assert chunk.content == "abc"
    assert chunk.next_offset is None


def test_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        resolve_artifact_path("../secret.txt", store_dir=tmp_path)

    with pytest.raises(ValueError):
        normalize_artifact_id("artifact://nested/secret.txt")
