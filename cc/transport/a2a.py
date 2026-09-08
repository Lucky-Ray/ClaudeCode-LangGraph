"""A2A transport — maps HarnessEvent stream to A2A protocol events.

Converts internal HarnessEvent flow into A2A TaskStatusUpdate stream
for inter-agent communication.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

from cc.events import EventKind, HarnessEvent
from cc.transport.a2a_schema import (
    Artifact,
    Message,
    Part,
    TaskStatus,
    TaskStatusUpdate,
)

logger = logging.getLogger(__name__)


class A2ATransport:
    """Maps HarnessEvent stream to A2A streaming protocol.

    Accumulates text deltas into messages, emits status updates as SSE events.
    """

    def __init__(self, task_id: str) -> None:
        self._task_id = task_id
        self._accumulated_text: list[str] = []
        self._artifacts: list[Artifact] = []
        self._status = TaskStatus.SUBMITTED

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def status(self) -> TaskStatus:
        return self._status

    def map_event(self, event: HarnessEvent) -> TaskStatusUpdate | None:
        """Map a single HarnessEvent to an A2A TaskStatusUpdate.

        Returns None if the event doesn't produce an A2A update.
        """
        kind = event.kind

        if kind == EventKind.TEXT_DELTA:
            self._status = TaskStatus.WORKING
            text = event.payload.get("text", "")
            self._accumulated_text.append(text)
            return TaskStatusUpdate(
                status=TaskStatus.WORKING,
                message=Message(
                    role="agent",
                    parts=[Part(type="text", text=text)],
                ),
            )

        elif kind == EventKind.THINKING_DELTA:
            self._status = TaskStatus.WORKING
            # Thinking is internal — emit working status without content
            return TaskStatusUpdate(status=TaskStatus.WORKING)

        elif kind == EventKind.TOOL_START:
            self._status = TaskStatus.WORKING
            tool_name = event.payload.get("tool_name", "")
            return TaskStatusUpdate(
                status=TaskStatus.WORKING,
                message=Message(
                    role="agent",
                    parts=[Part(type="text", text=f"[Using tool: {tool_name}]")],
                    metadata={"tool_name": tool_name},
                ),
            )

        elif kind == EventKind.TOOL_RESULT:
            # Tool results are internal — don't expose to A2A peer
            return None

        elif kind == EventKind.TURN_COMPLETE:
            self._status = TaskStatus.COMPLETED
            full_text = "".join(self._accumulated_text)
            if full_text:
                self._artifacts.append(
                    Artifact(
                        name="response",
                        parts=[Part(type="text", text=full_text)],
                    )
                )
            return TaskStatusUpdate(
                status=TaskStatus.COMPLETED,
                message=Message(
                    role="agent",
                    parts=[Part(type="text", text=full_text)] if full_text else [],
                ),
            )

        elif kind == EventKind.ERROR:
            self._status = TaskStatus.FAILED
            error_msg = event.payload.get("message", "Unknown error")
            return TaskStatusUpdate(
                status=TaskStatus.FAILED,
                message=Message(
                    role="agent",
                    parts=[Part(type="text", text=f"Error: {error_msg}")],
                ),
            )

        elif kind == EventKind.INPUT_REQUIRED:
            self._status = TaskStatus.INPUT_REQUIRED
            prompt = event.payload.get("prompt", "")
            return TaskStatusUpdate(
                status=TaskStatus.INPUT_REQUIRED,
                message=Message(
                    role="agent",
                    parts=[Part(type="text", text=prompt)],
                ),
            )

        return None

    def get_final_response(self) -> dict[str, Any]:
        """Build the final A2A TaskResponse dict."""
        full_text = "".join(self._accumulated_text)
        response: dict[str, Any] = {
            "id": self._task_id,
            "status": self._status.value,
        }
        if full_text:
            response["message"] = Message(
                role="agent",
                parts=[Part(type="text", text=full_text)],
            ).to_dict()
        if self._artifacts:
            response["artifacts"] = [a.to_dict() for a in self._artifacts]
        return response

    def to_sse_line(self, update: TaskStatusUpdate) -> str:
        """Format a TaskStatusUpdate as an SSE data line."""
        return f"data: {json.dumps(update.to_dict(), ensure_ascii=False)}\n\n"
