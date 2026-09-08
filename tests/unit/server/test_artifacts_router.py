"""Tests for artifact read API."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cc.config import reset_config
from cc.server.routers.artifacts import router
from cc.tools.artifacts import write_text_artifact


def test_get_artifact_slice(tmp_path, monkeypatch):
    monkeypatch.setenv("CC_TOOL_ARTIFACT_DIR", str(tmp_path))
    reset_config()
    ref = write_text_artifact("hello world", store_dir=tmp_path, label="api")

    app = FastAPI()
    app.include_router(router, prefix="/api/artifacts")
    client = TestClient(app)

    res = client.get(f"/api/artifacts/{ref.artifact_id}?offset=6&limit=5")
    assert res.status_code == 200
    data = res.json()
    assert data["content"] == "world"
    assert data["next_offset"] is None


def test_get_artifact_rejects_escape(tmp_path, monkeypatch):
    monkeypatch.setenv("CC_TOOL_ARTIFACT_DIR", str(tmp_path))
    reset_config()

    app = FastAPI()
    app.include_router(router, prefix="/api/artifacts")
    client = TestClient(app)

    res = client.get("/api/artifacts/bad$id")
    assert res.status_code == 400
