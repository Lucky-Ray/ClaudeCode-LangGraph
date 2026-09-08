"""A2A (Agent-to-Agent) protocol schema definitions.

Based on the Google A2A specification: https://google.github.io/A2A/
Defines the core data structures for inter-agent communication.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    """A2A task lifecycle states."""

    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    INPUT_REQUIRED = "input_required"


@dataclass
class Part:
    """A single content part in an A2A message."""

    type: str = "text"  # "text" | "file" | "data"
    text: str | None = None
    mime_type: str | None = None
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type}
        if self.text is not None:
            d["text"] = self.text
        if self.mime_type:
            d["mimeType"] = self.mime_type
        if self.data is not None:
            d["data"] = self.data
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Part:
        return cls(
            type=d.get("type", "text"),
            text=d.get("text"),
            mime_type=d.get("mimeType"),
            data=d.get("data"),
        )


@dataclass
class Message:
    """A2A message — a list of parts with a role."""

    role: str  # "user" | "agent"
    parts: list[Part] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Message:
        return cls(
            role=d.get("role", "user"),
            parts=[Part.from_dict(p) for p in d.get("parts", [])],
            metadata=d.get("metadata", {}),
        )

    @property
    def text(self) -> str:
        """Concatenate all text parts."""
        return "".join(p.text or "" for p in self.parts if p.type == "text")


@dataclass
class Artifact:
    """A2A artifact — output produced by the agent."""

    name: str = ""
    parts: list[Part] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.name:
            d["name"] = self.name
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass
class TaskStatusUpdate:
    """A2A task status update event (for streaming)."""

    status: TaskStatus
    message: Message | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"status": self.status.value}
        if self.message:
            d["message"] = self.message.to_dict()
        d["timestamp"] = self.timestamp
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskStatusUpdate:
        status_str = d.get("status", "submitted")
        status = TaskStatus(status_str) if status_str in TaskStatus._value2member_map_ else TaskStatus.SUBMITTED
        message_data = d.get("message")
        message = Message.from_dict(message_data) if message_data else None
        return cls(
            status=status,
            message=message,
            timestamp=d.get("timestamp", time.time()),
        )


@dataclass
class TaskRequest:
    """Incoming A2A task request."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    message: Message = field(default_factory=lambda: Message(role="user"))
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskRequest:
        return cls(
            id=d.get("id", str(uuid.uuid4())),
            message=Message.from_dict(d.get("message", {"role": "user", "parts": []})),
            metadata=d.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id}
        d["message"] = self.message.to_dict()
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass
class TaskResponse:
    """A2A task response (synchronous completion)."""

    id: str
    status: TaskStatus
    message: Message | None = None
    artifacts: list[Artifact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "status": self.status.value,
        }
        if self.message:
            d["message"] = self.message.to_dict()
        if self.artifacts:
            d["artifacts"] = [a.to_dict() for a in self.artifacts]
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskResponse:
        status_str = d.get("status", "submitted")
        status = TaskStatus(status_str) if status_str in TaskStatus._value2member_map_ else TaskStatus.SUBMITTED
        message_data = d.get("message")
        message = Message.from_dict(message_data) if message_data else None
        artifacts_data = d.get("artifacts", [])
        artifacts = [
            Artifact(
                name=a.get("name", ""),
                parts=[Part.from_dict(p) for p in a.get("parts", [])],
                metadata=a.get("metadata", {}),
            )
            for a in artifacts_data
        ]
        return cls(
            id=d.get("id", ""),
            status=status,
            message=message,
            artifacts=artifacts,
            metadata=d.get("metadata", {}),
        )
