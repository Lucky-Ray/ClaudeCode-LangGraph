"""Tests for the MCP server transport converters (Batch 15)."""

from __future__ import annotations

from typing import Any

from cc.mcp.server import tool_result_to_mcp_content, tool_to_mcp_schema
from cc.tools.base import Tool, ToolResult, ToolSchema


class _FakeTool(Tool):
    def __init__(self, name: str, description: str, schema: dict[str, Any]) -> None:
        self._name = name
        self._description = description
        self._schema = schema

    def get_name(self) -> str:
        return self._name

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self._name, description=self._description, input_schema=self._schema
        )

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        return ToolResult(content="ok")


class TestToolToMcpSchema:
    def test_maps_to_camelcase_input_schema(self) -> None:
        tool = _FakeTool("read", "Read a file", {"type": "object", "properties": {}})
        out = tool_to_mcp_schema(tool)
        assert out == {
            "name": "read",
            "description": "Read a file",
            "inputSchema": {"type": "object", "properties": {}},
        }

    def test_empty_schema_defaults_to_object(self) -> None:
        tool = _FakeTool("noop", "d", {})
        out = tool_to_mcp_schema(tool)
        assert out["inputSchema"] == {"type": "object"}


class TestToolResultToMcpContent:
    def test_string_content(self) -> None:
        out = tool_result_to_mcp_content(ToolResult(content="hello"))
        assert out == [{"type": "text", "text": "hello"}]

    def test_error_result_still_renders_content(self) -> None:
        out = tool_result_to_mcp_content(ToolResult(content="boom", is_error=True))
        assert out == [{"type": "text", "text": "boom"}]

    def test_text_blocks(self) -> None:
        result = ToolResult(content=[{"type": "text", "text": "line"}])
        out = tool_result_to_mcp_content(result)
        assert out == [{"type": "text", "text": "line"}]

    def test_image_block_passthrough(self) -> None:
        result = ToolResult(
            content=[
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "AAA",
                    },
                }
            ]
        )
        out = tool_result_to_mcp_content(result)
        assert out == [{"type": "image", "data": "AAA", "mimeType": "image/jpeg"}]

    def test_unknown_block_falls_back_to_text(self) -> None:
        result = ToolResult(content=[{"type": "weird", "foo": 1}])
        out = tool_result_to_mcp_content(result)
        assert out[0]["type"] == "text"

    def test_empty_list_yields_empty_text(self) -> None:
        out = tool_result_to_mcp_content(ToolResult(content=[]))
        assert out == [{"type": "text", "text": ""}]
