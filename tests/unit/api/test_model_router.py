"""Tests for cc.api.router — ModelProfile + SimpleModelRouter."""

from __future__ import annotations

from cc.api.router import ModelProfile, SimpleModelRouter


class TestModelProfile:
    def test_matches_hint_exact(self) -> None:
        p = ModelProfile(name="m", provider="p", strengths=["coding", "reasoning"])
        assert p.matches_hint("coding")
        assert p.matches_hint("reasoning")
        assert not p.matches_hint("translation")

    def test_matches_hint_case_insensitive(self) -> None:
        p = ModelProfile(name="m", provider="p", strengths=["Coding"])
        assert p.matches_hint("coding")
        assert p.matches_hint("CODING")

    def test_matches_hint_partial(self) -> None:
        p = ModelProfile(name="m", provider="p", strengths=["code_generation"])
        assert p.matches_hint("code")

    def test_to_dict_from_dict_roundtrip(self) -> None:
        p = ModelProfile(name="gpt-4", provider="openai", strengths=["reasoning"], cost_tier=3, max_context=128_000)
        d = p.to_dict()
        p2 = ModelProfile.from_dict(d)
        assert p2.name == p.name
        assert p2.provider == p.provider
        assert p2.strengths == p.strengths
        assert p2.cost_tier == p.cost_tier
        assert p2.max_context == p.max_context


class TestSimpleModelRouter:
    def _make_router(self) -> SimpleModelRouter:
        router = SimpleModelRouter()
        router.register(ModelProfile(
            name="claude-sonnet",
            provider="anthropic",
            strengths=["coding", "analysis"],
            cost_tier=2,
            max_context=200_000,
        ))
        router.register(ModelProfile(
            name="deepseek-reasoner",
            provider="openai",
            strengths=["reasoning"],
            cost_tier=1,
            max_context=128_000,
        ))
        router.register(ModelProfile(
            name="gemini-pro",
            provider="gemini",
            strengths=["analysis", "cheap"],
            cost_tier=1,
            max_context=1_000_000,
        ))
        return router

    def test_select_by_strength_match(self) -> None:
        router = self._make_router()
        p = router.select(task_hint="reasoning")
        assert p.name == "deepseek-reasoner"

    def test_select_coding_matches_claude(self) -> None:
        router = self._make_router()
        p = router.select(task_hint="coding")
        # claude-sonnet and gemini-pro could both match, but claude has "coding" explicitly
        assert p.name == "claude-sonnet"

    def test_select_cheap_returns_lowest_cost(self) -> None:
        router = self._make_router()
        p = router.select(task_hint="cheap")
        assert p.cost_tier == 1

    def test_select_no_hint_returns_default(self) -> None:
        router = self._make_router()
        p = router.select()
        # Default is first registered
        assert p.name == "claude-sonnet"

    def test_select_filters_by_context(self) -> None:
        router = self._make_router()
        # deepseek has max 128k, asking for 150k should exclude it
        p = router.select(task_hint="reasoning", estimated_tokens=150_000)
        # deepseek filtered out, no other "reasoning" match, falls back
        assert p.max_context >= 150_000

    def test_select_all_too_small_returns_largest(self) -> None:
        router = SimpleModelRouter()
        router.register(ModelProfile(name="small", provider="p", max_context=1000))
        router.register(ModelProfile(name="bigger", provider="p", max_context=5000))
        p = router.select(estimated_tokens=10_000)
        assert p.name == "bigger"

    def test_no_profiles_raises(self) -> None:
        router = SimpleModelRouter()
        import pytest
        with pytest.raises(ValueError, match="No model profiles"):
            router.select()

    def test_from_env_none_when_not_set(self, monkeypatch: object) -> None:
        import os
        # Ensure env is clean
        os.environ.pop("CC_MODEL_PROFILES", None)
        result = SimpleModelRouter.from_env()
        assert result is None

    def test_from_env_parses_json(self, monkeypatch: object) -> None:
        import json
        import os

        profiles = [
            {"name": "test-model", "provider": "openai", "strengths": ["coding"], "cost_tier": 1},
        ]
        os.environ["CC_MODEL_PROFILES"] = json.dumps(profiles)
        try:
            router = SimpleModelRouter.from_env()
            assert router is not None
            p = router.select(task_hint="coding")
            assert p.name == "test-model"
        finally:
            os.environ.pop("CC_MODEL_PROFILES", None)

    def test_from_env_invalid_json_returns_none(self) -> None:
        import os
        os.environ["CC_MODEL_PROFILES"] = "not json {"
        try:
            result = SimpleModelRouter.from_env()
            assert result is None
        finally:
            os.environ.pop("CC_MODEL_PROFILES", None)
