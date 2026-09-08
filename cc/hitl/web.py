"""Helpers for Web/LangGraph HITL flows."""

from __future__ import annotations

from typing import Any

from cc.hitl.contract import InterruptRequest


def build_interrupt_payload(request: InterruptRequest) -> dict[str, Any]:
    """Convert an InterruptRequest into the payload stored in LangGraph interrupts."""
    payload: dict[str, Any] = {
        "type": "ask_user",
        "question": request.question,
    }
    if request.choices:
        payload["choices"] = request.choices
    if request.metadata:
        payload["metadata"] = request.metadata
    return payload


def extract_pending_interrupt_question(graph_state: Any) -> str | None:
    """Read the pending question from a LangGraph state object."""
    if not graph_state or not getattr(graph_state, "next", None):
        return None

    for task in getattr(graph_state, "tasks", []):
        interrupts = getattr(task, "interrupts", None) or []
        for intr in interrupts:
            value = getattr(intr, "value", None)
            if isinstance(value, dict) and value.get("type") == "ask_user":
                return value.get("question", "")
    return None
