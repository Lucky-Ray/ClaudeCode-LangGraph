"""Session management — persistence, compaction, and backend abstraction.

Key interfaces:
- SessionBackend: Protocol for session storage (JSONL, Memory, Redis, etc.)
- CompactionStrategy: Protocol for deciding when/how to compact
- SessionData: Complete session state (messages + metadata)
"""

from cc.session.base import CompactionStrategy, SessionBackend, SessionData, SessionMeta
from cc.session.factory import SessionConfig, create_backend

__all__ = [
    "CompactionStrategy",
    "SessionBackend",
    "SessionConfig",
    "SessionData",
    "SessionMeta",
    "create_backend",
]
