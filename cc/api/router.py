"""Model Router — semantic-aware model selection.

Inspired by NooS ModelRouter: given a task hint (e.g. "reasoning", "coding",
"analysis", "cheap") and estimated token count, select the optimal ModelProfile
from a registry of available providers.

Usage:
    from cc.api.router import SimpleModelRouter, ModelProfile

    router = SimpleModelRouter()
    router.register(ModelProfile(
        name="claude-sonnet-4-20250514",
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

    profile = router.select(task_hint="reasoning", estimated_tokens=5000)
    # -> deepseek-reasoner (matches "reasoning" strength)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@dataclass
class ModelProfile:
    """Describes a model's capabilities and constraints."""

    name: str
    provider: str  # "anthropic" | "openai" | "gemini"
    strengths: list[str] = field(default_factory=list)
    cost_tier: int = 2  # 1=cheap, 2=standard, 3=expensive
    max_context: int = 200_000

    def matches_hint(self, hint: str) -> bool:
        """Check if this model matches a task hint."""
        hint_lower = hint.lower()
        return any(s.lower() in hint_lower or hint_lower in s.lower() for s in self.strengths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "strengths": self.strengths,
            "cost_tier": self.cost_tier,
            "max_context": self.max_context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelProfile:
        return cls(
            name=data["name"],
            provider=data["provider"],
            strengths=data.get("strengths", []),
            cost_tier=data.get("cost_tier", 2),
            max_context=data.get("max_context", 200_000),
        )


@runtime_checkable
class ModelRouter(Protocol):
    """Protocol for model routing strategies."""

    def select(
        self,
        task_hint: str = "",
        estimated_tokens: int = 0,
    ) -> ModelProfile:
        """Select the best model for the given task.

        Args:
            task_hint: Semantic hint about the task type
                (e.g. "reasoning", "coding", "analysis", "cheap").
            estimated_tokens: Estimated input tokens for context-window filtering.

        Returns:
            The selected ModelProfile.
        """
        ...

    def register(self, profile: ModelProfile) -> None:
        """Register a model profile."""
        ...


class SimpleModelRouter:
    """Tag-based model router with cost-tier fallback.

    Selection logic:
    1. Filter models whose max_context >= estimated_tokens
    2. If task_hint is given, prefer models whose strengths match the hint
    3. Among matches, prefer lower cost_tier (cheaper)
    4. If no match, fall back to the first registered model (default)

    Supports loading profiles from CC_MODEL_PROFILES env (JSON array).
    """

    def __init__(self) -> None:
        self._profiles: list[ModelProfile] = []
        self._default: ModelProfile | None = None

    def register(self, profile: ModelProfile) -> None:
        """Register a model profile. First registered becomes the default."""
        self._profiles.append(profile)
        if self._default is None:
            self._default = profile

    def select(
        self,
        task_hint: str = "",
        estimated_tokens: int = 0,
    ) -> ModelProfile:
        """Select the best model based on hint and token estimate."""
        if not self._profiles:
            raise ValueError("No model profiles registered in router")

        # Filter by context window
        candidates = [
            p for p in self._profiles
            if p.max_context >= estimated_tokens
        ]
        if not candidates:
            # All models too small — use the one with largest context
            candidates = sorted(self._profiles, key=lambda p: p.max_context, reverse=True)
            return candidates[0]

        # If "cheap" hint, select lowest cost_tier regardless of strength match
        if task_hint.lower() == "cheap":
            return min(candidates, key=lambda p: p.cost_tier)

        # Match by task hint
        if task_hint:
            matches = [p for p in candidates if p.matches_hint(task_hint)]
            if matches:
                # Among matches, prefer cheaper
                return min(matches, key=lambda p: p.cost_tier)

        # No hint or no match — return default if in candidates, else cheapest
        if self._default and self._default in candidates:
            return self._default
        return min(candidates, key=lambda p: p.cost_tier)

    @classmethod
    def from_env(cls) -> SimpleModelRouter | None:
        """Build a router from CC_MODEL_PROFILES env var (JSON array).

        Returns None if the env var is not set or empty.

        Example env value:
            CC_MODEL_PROFILES='[
                {"name":"claude-sonnet-4-20250514","provider":"anthropic","strengths":["coding"],"cost_tier":2},
                {"name":"deepseek-reasoner","provider":"openai","strengths":["reasoning"],"cost_tier":1}
            ]'
        """
        raw = os.environ.get("CC_MODEL_PROFILES", "").strip()
        if not raw:
            return None

        try:
            profiles_data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("CC_MODEL_PROFILES is not valid JSON, ignoring model router")
            return None

        if not isinstance(profiles_data, list) or not profiles_data:
            return None

        router = cls()
        for item in profiles_data:
            if isinstance(item, dict) and "name" in item and "provider" in item:
                router.register(ModelProfile.from_dict(item))

        return router if router._profiles else None
