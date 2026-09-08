"""Plan schema — structured workflow definitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

_RL_FIELDS = frozenset({"max_tokens", "max_turns", "max_file_writes"})


@dataclass
class PlanResourceLimits:
    """Resource limits bound to a plan."""

    max_tokens: int | None = None
    max_turns: int | None = None
    max_file_writes: int | None = None


@dataclass
class Plan:
    """Structured plan loaded from YAML."""

    workflow: str
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    guard: str = ""
    audit: bool = True
    resource_limits: PlanResourceLimits = field(default_factory=PlanResourceLimits)

    @property
    def hash(self) -> str:
        """SHA256 of full plan content for audit trace binding."""
        payload = {
            "workflow": self.workflow,
            "description": self.description,
            "params": self.params,
            "guard": self.guard,
            "audit": self.audit,
            "resource_limits": asdict(self.resource_limits),
        }
        content = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, path: str) -> Plan:
        """Load plan from YAML file."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "pyyaml is required to load plans. Install with: pip install pyyaml"
            ) from e

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        rl = data.get("resource_limits") or {}
        filtered = {k: v for k, v in rl.items() if k in _RL_FIELDS}
        return cls(
            workflow=data["workflow"],
            description=data.get("description", ""),
            params=data.get("params") or {},
            guard=data.get("guard", ""),
            audit=data.get("audit", True),
            resource_limits=PlanResourceLimits(**filtered) if filtered else PlanResourceLimits(),
        )
