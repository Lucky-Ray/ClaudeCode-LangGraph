"""Tests for unified configuration system."""

from __future__ import annotations

import os
from unittest.mock import patch

from cc.config import CCConfig, load_config, reset_config, get_config


class TestLoadConfig:
    """Tests for config loading from environment."""

    def setup_method(self) -> None:
        reset_config()

    def teardown_method(self) -> None:
        reset_config()

    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = load_config()
        assert cfg.model == "claude-sonnet-4-20250514"
        assert cfg.max_tokens == 16384
        assert cfg.max_turns == 50
        assert cfg.max_retries == 3
        assert cfg.rate_limit_qpm is None
        assert cfg.fallback_model is None
        assert cfg.session_backend == "jsonl"
        assert cfg.compaction_enabled is False
        assert cfg.structured_final_output_enabled is True
        assert cfg.final_output_audit_enabled is True
        assert cfg.rag_max_hops == 2
        assert cfg.rag_evidence_max_tokens == 1500
        assert cfg.tool_artifact_dir

    def test_reads_env_vars(self) -> None:
        env = {
            "ANTHROPIC_API_KEY": "sk-test-123",
            "ANTHROPIC_MODEL": "claude-haiku-4-5-20251001",
            "CC_MAX_TOKENS": "8192",
            "CC_MAX_TURNS": "25",
            "CC_MAX_RETRIES": "5",
            "CC_RATE_LIMIT_QPM": "60",
            "ANTHROPIC_FALLBACK_MODEL": "claude-sonnet-4-20250514",
            "CC_COMPACTION": "1",
            "CC_TRACING": "true",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config()
        assert cfg.api_key == "sk-test-123"
        assert cfg.model == "claude-haiku-4-5-20251001"
        assert cfg.max_tokens == 8192
        assert cfg.max_turns == 25
        assert cfg.max_retries == 5
        assert cfg.rate_limit_qpm == 60
        assert cfg.fallback_model == "claude-sonnet-4-20250514"
        assert cfg.compaction_enabled is True
        assert cfg.tracing_enabled is True

    def test_final_output_env_flags(self) -> None:
        env = {
            "CC_STRUCTURED_FINAL_OUTPUT": "0",
            "CC_FINAL_OUTPUT_AUDIT_ENABLED": "false",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config()
        assert cfg.structured_final_output_enabled is False
        assert cfg.final_output_audit_enabled is False

    def test_rag_budget_env_flags(self) -> None:
        env = {
            "CC_RAG_MAX_HOPS": "3",
            "CC_RAG_EVIDENCE_MAX_TOKENS": "900",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config()
        assert cfg.rag_max_hops == 3
        assert cfg.rag_evidence_max_tokens == 900

    def test_artifact_and_sandbox_policy_env_flags(self) -> None:
        env = {
            "CC_TOOL_ARTIFACT_DIR": "/tmp/cc-artifacts",
            "CC_BASH_SANDBOX_ALLOWED_COMMANDS": "ls,git",
            "CC_BASH_SANDBOX_DENIED_COMMANDS": "rm,shutdown",
            "CC_BASH_SANDBOX_MAX_TIMEOUT_MS": "3000",
            "CC_BASH_SANDBOX_TEMP_WORKDIR": "0",
            "CC_BASH_SANDBOX_INHERIT_CWD": "1",
            "CC_BASH_SANDBOX_SCRUB_PROXY_ENV": "0",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config()
        assert cfg.tool_artifact_dir == "/tmp/cc-artifacts"
        assert cfg.bash_sandbox_allowed_commands == ["ls", "git"]
        assert cfg.bash_sandbox_denied_commands == ["rm", "shutdown"]
        assert cfg.bash_sandbox_max_timeout_ms == 3000
        assert cfg.bash_sandbox_use_temp_workdir is False
        assert cfg.bash_sandbox_inherit_cwd is True
        assert cfg.bash_sandbox_scrub_proxy_env is False

    def test_auth_token_fallback(self) -> None:
        env = {"ANTHROPIC_AUTH_TOKEN": "sk-auth-456"}
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config()
        assert cfg.api_key == "sk-auth-456"

    def test_overrides_take_precedence(self) -> None:
        env = {"ANTHROPIC_MODEL": "from-env"}
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config(model="from-override")
        assert cfg.model == "from-override"

    def test_config_is_frozen(self) -> None:
        cfg = load_config()
        import pytest
        with pytest.raises(Exception):  # FrozenInstanceError
            cfg.model = "other"  # type: ignore[misc]


class TestGetConfig:
    """Tests for singleton behavior."""

    def setup_method(self) -> None:
        reset_config()

    def teardown_method(self) -> None:
        reset_config()

    def test_singleton(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k1"}, clear=True):
            c1 = get_config()
            c2 = get_config()
        assert c1 is c2

    def test_reset(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k1"}, clear=True):
            c1 = get_config()
        reset_config()
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k2"}, clear=True):
            c2 = get_config()
        assert c1 is not c2


class TestCCConfig:
    """Tests for CCConfig dataclass."""

    def test_immutable(self) -> None:
        cfg = CCConfig()
        import pytest
        with pytest.raises(Exception):
            cfg.model = "x"  # type: ignore[misc]

    def test_to_dict_like(self) -> None:
        cfg = CCConfig(model="test-model", max_tokens=4096)
        assert cfg.model == "test-model"
        assert cfg.max_tokens == 4096
