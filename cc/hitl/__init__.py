"""Human-in-the-loop abstractions."""

from cc.hitl.cli import CliInterruptManager
from cc.hitl.contract import InterruptManager, InterruptRequest, InterruptResponse
from cc.hitl.web import build_interrupt_payload, extract_pending_interrupt_question

__all__ = [
    "CliInterruptManager",
    "InterruptManager",
    "InterruptRequest",
    "InterruptResponse",
    "build_interrupt_payload",
    "extract_pending_interrupt_question",
]
