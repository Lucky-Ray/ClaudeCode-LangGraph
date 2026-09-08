"""MCP server transport — expose CC's own tools as an MCP server.

The mirror image of :mod:`cc.mcp.client`: instead of CC connecting *out* to
external MCP servers, this lets another agent (Claude Desktop, Cursor, a parent
CC instance, ...) connect *in* and call CC's built-in tools over the standard
MCP stdio transport.

The pure converters (:func:`tool_to_mcp_schema` /
:func:`tool_result_to_mcp_content`) carry no SDK dependency and are unit-tested
directly. The ``mcp`` SDK is imported lazily inside :func:`build_mcp_server` /
:func:`run_stdio_server`, so importing this module never requires it and the
feature degrades gracefully when the SDK is absent.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cc.tools.base import Tool, ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

DEFAULT_SERVER_NAME = "claude-code"


# --------------------------------------------------------------------------- #
# Pure converters (no SDK dependency)
# --------------------------------------------------------------------------- #
def tool_to_mcp_schema(tool: Tool) -> dict[str, Any]:
    """Convert a CC :class:`Tool` into an MCP tool-listing descriptor.

    MCP's ``list_tools`` expects ``{name, description, inputSchema}`` (camelCase
    ``inputSchema``), distinct from Anthropic's ``input_schema``.
    """
    schema = tool.get_schema()
    return {
        "name": schema.name,
        "description": schema.description,
        "inputSchema": schema.input_schema or {"type": "object"},
    }


def tool_result_to_mcp_content(result: ToolResult) -> list[dict[str, Any]]:
    """Convert a CC :class:`ToolResult` into a list of MCP content blocks.

    Text stays text; structured image blocks are passed through in MCP's
    ``{type:"image", data, mimeType}`` shape. ``is_error`` is conveyed by the
    caller (``call_tool`` sets ``isError``); here we only render content.
    """
    content = result.content

    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            blocks.append({"type": "text", "text": str(block)})
            continue
        btype = block.get("type")
        if btype == "text":
            blocks.append({"type": "text", "text": block.get("text", "")})
        elif btype == "image":
            source = block.get("source", {})
            blocks.append(
                {
                    "type": "image",
                    "data": source.get("data", ""),
                    "mimeType": source.get("media_type", "image/png"),
                }
            )
        else:
            blocks.append({"type": "text", "text": str(block)})

    return blocks or [{"type": "text", "text": ""}]


# --------------------------------------------------------------------------- #
# Server construction (lazy SDK import)
# --------------------------------------------------------------------------- #
def build_mcp_server(registry: ToolRegistry, name: str = DEFAULT_SERVER_NAME) -> Any:
    """Build an ``mcp.server.Server`` exposing every tool in ``registry``.

    Returns ``None`` if the ``mcp`` SDK is not installed (graceful degradation).
    Registers two handlers: ``list_tools`` (advertises CC tools) and
    ``call_tool`` (dispatches to the matching CC tool and maps the result).
    """
    try:
        from mcp.server import Server
        from mcp.types import TextContent, Tool as McpTool
    except ImportError:
        logger.warning("MCP SDK not installed. Run: pip install mcp")
        return None

    server: Any = Server(name)

    @server.list_tools()
    async def _list_tools() -> list[Any]:
        tools: list[Any] = []
        for tool in registry.list_tools():
            desc = tool_to_mcp_schema(tool)
            tools.append(
                McpTool(
                    name=desc["name"],
                    description=desc["description"],
                    inputSchema=desc["inputSchema"],
                )
            )
        return tools

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any] | None) -> list[Any]:
        tool = registry.get(name)
        if tool is None:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]
        try:
            result = await tool.execute(arguments or {})
        except Exception as e:  # noqa: BLE001 - surface as tool error text
            logger.exception("MCP tool %s failed", name)
            return [TextContent(type="text", text=f"Tool error: {e}")]

        blocks = tool_result_to_mcp_content(result)
        out: list[Any] = []
        for block in blocks:
            if block.get("type") == "text":
                out.append(TextContent(type="text", text=block.get("text", "")))
            else:
                # Fall back to a text rendering for non-text blocks the basic
                # transport can't represent natively.
                out.append(TextContent(type="text", text=str(block)))
        return out

    return server


async def run_stdio_server(registry: ToolRegistry, name: str = DEFAULT_SERVER_NAME) -> None:
    """Run CC's tools as an MCP server over stdio until the client disconnects.

    Raises :class:`RuntimeError` if the ``mcp`` SDK is unavailable so the CLI can
    print an actionable message.
    """
    server = build_mcp_server(registry, name)
    if server is None:
        raise RuntimeError("MCP SDK not installed. Run: pip install mcp")

    from mcp.server.stdio import stdio_server

    logger.info("Starting MCP server '%s' over stdio (%d tools)", name, len(registry.list_tools()))
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )
