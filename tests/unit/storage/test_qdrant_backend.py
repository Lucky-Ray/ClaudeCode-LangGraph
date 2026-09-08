"""Tests for Qdrant/Milvus backend (mock client) and create_vector_backend factory (Batch 41)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from cc.config import CCConfig, load_config


# Check optional backend availability
_qdrant_available = False
_milvus_available = False
try:
    import qdrant_client
    _qdrant_available = True
except ImportError:
    pass
try:
    import pymilvus
    _milvus_available = True
except ImportError:
    pass


class TestCreateVectorBackend:
    """Test create_vector_backend factory function."""

    def test_chroma_default(self):
        """Default config creates ChromaVectorBackend."""
        from cc.storage import create_vector_backend
        cfg = load_config(vector_backend="chroma")
        backend = create_vector_backend(cfg)
        from cc.storage.vector_backend import ChromaVectorBackend
        assert isinstance(backend, ChromaVectorBackend)

    def test_qdrant_fallback_when_not_installed(self):
        """Qdrant backend falls back to Chroma when qdrant-client not installed."""
        from cc.storage import create_vector_backend
        cfg = load_config(vector_backend="qdrant")
        # Mock the import to fail
        with patch.dict("sys.modules", {"qdrant_client": None, "cc.storage.qdrant_backend": None}):
            backend = create_vector_backend(cfg)
            from cc.storage.vector_backend import ChromaVectorBackend
            assert isinstance(backend, ChromaVectorBackend)

    def test_milvus_fallback_when_not_installed(self):
        """Milvus backend falls back to Chroma when pymilvus not installed."""
        from cc.storage import create_vector_backend
        cfg = load_config(vector_backend="milvus")
        with patch.dict("sys.modules", {"pymilvus": None, "cc.storage.milvus_backend": None}):
            backend = create_vector_backend(cfg)
            from cc.storage.vector_backend import ChromaVectorBackend
            assert isinstance(backend, ChromaVectorBackend)

    def test_pgvector_created_even_without_db(self):
        """PgVectorBackend is created even without real PostgreSQL (lazy init)."""
        from cc.storage import create_vector_backend
        from cc.storage.vector_backend import PgVectorBackend
        cfg = load_config(vector_backend="pgvector")
        backend = create_vector_backend(cfg)
        # PgVectorBackend uses lazy init — constructor succeeds even without DB
        assert isinstance(backend, PgVectorBackend)

    def test_invalid_backend_type_defaults_chroma(self):
        """Unknown backend type defaults to Chroma."""
        from cc.storage import create_vector_backend
        cfg = load_config(vector_backend="unknown")
        backend = create_vector_backend(cfg)
        from cc.storage.vector_backend import ChromaVectorBackend
        assert isinstance(backend, ChromaVectorBackend)


@pytest.mark.skipif(not _qdrant_available, reason="qdrant-client not installed")
class TestQdrantBackendMock:
    """Test QdrantBackend with mocked Qdrant client."""

    def test_save_and_search_mock(self):
        """Mock Qdrant client for save + search roundtrip."""
        from cc.storage.qdrant_backend import QdrantBackend

        backend = QdrantBackend(url="http://mock:6333")
        mock_client = MagicMock()
        mock_client.get_collections().collections = []
        mock_client.search.return_value = [
            MagicMock(id="d1", score=0.7, payload={"content": "test", "scope": "/p"}),
        ]
        backend._client = mock_client
        backend._initialized = True

        backend.save("d1", "test content", [0.1] * 384, {"scope": "/p", "type": "project"})
        mock_client.upsert.assert_called_once()

        results = backend.search([0.1] * 384, k=5, scope="/p")
        assert len(results) == 1
        assert results[0]["id"] == "d1"

    def test_delete_mock(self):
        from cc.storage.qdrant_backend import QdrantBackend

        backend = QdrantBackend(url="http://mock:6333")
        mock_client = MagicMock()
        backend._client = mock_client
        backend._initialized = True

        backend.delete("d1")
        mock_client.delete.assert_called_once()

    def test_count_mock(self):
        from cc.storage.qdrant_backend import QdrantBackend

        backend = QdrantBackend(url="http://mock:6333")
        mock_client = MagicMock()
        mock_result = MagicMock()
        mock_result.count = 5
        mock_client.count.return_value = mock_result
        backend._client = mock_client
        backend._initialized = True

        count = backend.count(scope="/p")
        assert count == 5


@pytest.mark.skipif(not _milvus_available, reason="pymilvus not installed")
class TestMilvusBackendMock:
    """Test MilvusBackend with mocked Milvus client."""

    def test_save_mock(self):
        from cc.storage.milvus_backend import MilvusBackend

        backend = MilvusBackend(url="http://mock:19530")
        mock_client = MagicMock()
        backend._client = mock_client
        backend._initialized = True

        backend.save("d1", "test content", [0.1] * 384, {"scope": "/p"})
        mock_client.insert.assert_called_once()

    def test_search_mock(self):
        from cc.storage.milvus_backend import MilvusBackend

        backend = MilvusBackend(url="http://mock:19530")
        mock_client = MagicMock()
        mock_client.search.return_value = [[
            {"id": "d1", "distance": 0.7, "entity": {"content": "test", "scope": "/p"}},
        ]]
        backend._client = mock_client
        backend._initialized = True

        results = backend.search([0.1] * 384, k=5)
        assert len(results) == 1

    def test_count_mock(self):
        from cc.storage.milvus_backend import MilvusBackend

        backend = MilvusBackend(url="http://mock:19530")
        mock_client = MagicMock()
        mock_client.query.return_value = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
        backend._client = mock_client
        backend._initialized = True

        count = backend.count()
        assert count == 3


class TestVectorBackendConfig:
    """Test vector_backend config loading."""

    def test_config_has_vector_backend(self):
        """CCConfig has vector_backend field."""
        cfg = load_config()
        assert hasattr(cfg, "vector_backend")
        assert cfg.vector_backend in ("pgvector", "chroma", "qdrant", "milvus")

    def test_config_has_qdrant_url(self):
        """CCConfig has qdrant_url field."""
        cfg = load_config()
        assert hasattr(cfg, "qdrant_url")

    def test_config_has_milvus_url(self):
        """CCConfig has milvus_url field."""
        cfg = load_config()
        assert hasattr(cfg, "milvus_url")