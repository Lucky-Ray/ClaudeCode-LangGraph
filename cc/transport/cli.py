"""CLI transport for HarnessEvent rendering."""

from __future__ import annotations

from rich.text import Text

from cc.events import EventKind, HarnessEvent
from cc.ui.renderer import console


class CliTransport:
    """Render standardized harness events to the terminal."""

    def handle_event(self, event: HarnessEvent) -> None:
        if event.kind == EventKind.TEXT_DELTA:
            console.print(event.payload.get("text", ""), end="", highlight=False)
        elif event.kind == EventKind.THINKING_DELTA:
            console.print(Text(event.payload.get("text", ""), style="dim"), end="")
        elif event.kind == EventKind.TOOL_START:
            console.print()
            console.print(Text(f"  [{event.payload.get('tool_name', '')}] ", style="bold cyan"), end="")
            input_preview = str(event.payload.get("input", {}))
            if len(input_preview) > 120:
                input_preview = input_preview[:120] + "..."
            console.print(Text(input_preview, style="dim"))
        elif event.kind == EventKind.TOOL_RESULT:
            content = str(event.payload.get("content", ""))
            if event.payload.get("is_error"):
                console.print(Text(f"  Error: {content[:200]}", style="red"))
            else:
                preview = content[:200]
                if len(content) > 200:
                    preview += "..."
                console.print(Text(f"  {preview}", style="dim green"))
        elif event.kind == EventKind.COMPACT_OCCURRED:
            console.print()
            console.print(Text("  [Context compacted]", style="bold yellow"))
        elif event.kind == EventKind.TURN_COMPLETE:
            if event.payload.get("stop_reason") == "end_turn":
                console.print()
            input_tokens = int(event.payload.get("input_tokens", 0))
            output_tokens = int(event.payload.get("output_tokens", 0))
            if input_tokens > 0 or output_tokens > 0:
                console.print(Text(f"  ({input_tokens} in / {output_tokens} out tokens)", style="dim"))
        elif event.kind == EventKind.ERROR:
            console.print()
            console.print(Text(f"Error: {event.payload.get('message', '')}", style="bold red"))
