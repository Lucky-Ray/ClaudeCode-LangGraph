"""CLI implementation of the HITL contract."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.console import Console

from cc.hitl.contract import InterruptRequest, InterruptResponse


class CliInterruptManager:
    """Interrupt manager backed by terminal input.

    Optionally persists the pending interrupt (opt-in) so that if the process
    exits before the user answers, the interrupt point can be recovered on the
    next start. When ``store``/``session_id`` are omitted the behaviour is
    identical to the original in-memory-only manager (fully backward compatible).
    """

    def __init__(
        self,
        input_fn: Callable[[str], str] | None = None,
        store: Any | None = None,
        session_id: str = "",
    ) -> None:
        self._input_fn = input_fn
        self._store = store
        self._session_id = session_id

    async def request_input(self, request: InterruptRequest) -> InterruptResponse:
        # Persist the pending interrupt BEFORE blocking, so an abnormal exit
        # (Ctrl+C / Ctrl+D / crash) leaves a recoverable row behind.
        await self._save_pending(request)

        try:
            if self._input_fn is not None:
                answer = self._input_fn(request.question)
            else:
                console = Console()
                console.print(f"\n[bold yellow]Question:[/] {request.question}")
                if request.choices:
                    console.print(f"[dim]Choices: {', '.join(request.choices)}[/]")
                answer = console.input("[bold blue]Answer: [/]")
        except (EOFError, KeyboardInterrupt):
            # User aborted without answering — KEEP the pending row so the next
            # start can detect and resume it. Re-raise for the caller to handle.
            raise

        # Answered normally — clear the pending row (HITL cycle complete).
        await self._clear_pending()
        return InterruptResponse(value=answer)

    async def _save_pending(self, request: InterruptRequest) -> None:
        if self._store is None or not self._session_id:
            return
        try:
            await self._store.save_pending(
                session_id=self._session_id,
                prompt=request.question,
                choices=request.choices,
                context=dict(request.metadata or {}),
            )
        except Exception:
            pass  # persistence is best-effort; never block the interaction

    async def _clear_pending(self) -> None:
        if self._store is None or not self._session_id:
            return
        try:
            await self._store.clear(self._session_id)
        except Exception:
            pass
