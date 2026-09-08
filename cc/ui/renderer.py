"""Terminal UI renderer using Rich."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.text import Text

if TYPE_CHECKING:
    from cc.core.events import QueryEvent

console = Console()
_cli_transport = None


def render_event(event: QueryEvent) -> None:
    """Render a QueryEvent via the standardized transport layer."""
    global _cli_transport
    from cc.events import from_query_event
    from cc.transport.cli import CliTransport

    if _cli_transport is None:
        _cli_transport = CliTransport()

    _cli_transport.handle_event(from_query_event(event))


def print_welcome() -> None:
    """Print the welcome banner."""
    console.print()
    console.print(Text("cc-python-claude v0.1.0", style="bold blue"))
    console.print(Text("Type your message, or /help for commands. Ctrl+C to interrupt, Ctrl+D to exit.", style="dim"))
    console.print()


def print_prompt() -> str:
    """Display the input prompt and read user input."""
    try:
        return console.input("[bold blue]> [/]")
    except EOFError:
        raise
    except KeyboardInterrupt:
        console.print()
        return ""
