"""Message type adapters between internal types and LangChain types."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

logger = logging.getLogger(__name__)


def to_lc_messages(messages: list[Any]) -> list[BaseMessage]:
    """Convert internal Message types to LangChain BaseMessage types.

    Handles:
    - UserMessage -> HumanMessage
    - AssistantMessage -> AIMessage (preserves tool_calls, thinking, usage)
    - SystemMessage -> SystemMessage
    - CompactBoundaryMessage -> HumanMessage with summary prefix
    """
    result: list[BaseMessage] = []
    for msg in messages:
        msg_type = getattr(msg, "type", None)

        if msg_type == "user":
            content = msg.content
            if isinstance(content, list):
                # Has content blocks (text, tool_result, image)
                lc_content = _convert_user_content_blocks(content)
                result.append(HumanMessage(content=lc_content))
            else:
                result.append(HumanMessage(content=content))

        elif msg_type == "assistant":
            content = msg.content if isinstance(msg.content, list) else [msg.content] if msg.content else []
            tool_calls = _extract_tool_calls(msg)
            additional_kwargs = _extract_additional_kwargs(msg)
            response_metadata = _extract_response_metadata(msg)

            result.append(AIMessage(
                content=_convert_assistant_content(content),
                tool_calls=tool_calls,
                additional_kwargs=additional_kwargs,
                response_metadata=response_metadata,
            ))

        elif msg_type == "system":
            result.append(SystemMessage(content=msg.content))

        elif msg_type == "compact_boundary":
            # CompactBoundaryMessage becomes a HumanMessage with summary prefix
            result.append(HumanMessage(
                content=f"[Previous conversation summary]\n{msg.summary}"
            ))

        else:
            logger.warning("Unknown message type: %s, converting to HumanMessage", msg_type)
            content = getattr(msg, "content", str(msg))
            result.append(HumanMessage(content=str(content)))

    return result


def from_lc_messages(lc_messages: list[BaseMessage]) -> list[Any]:
    """Convert LangChain BaseMessage types back to internal Message types.

    This is used when converting state back for session storage and
    for components that still use the internal message format.
    """
    from cc.models.messages import (
        AssistantMessage,
        CompactBoundaryMessage,
        SystemMessage as InternalSystemMessage,
        UserMessage,
        create_assistant_message,
        create_user_message,
    )

    result: list[Any] = []
    for msg in lc_messages:
        if isinstance(msg, HumanMessage):
            content = msg.content
            # Check if this is a compact boundary message
            if isinstance(content, str) and content.startswith("[Previous conversation summary]"):
                summary = content.replace("[Previous conversation summary]\n", "")
                result.append(CompactBoundaryMessage(summary=summary))
            else:
                result.append(create_user_message(content))

        elif isinstance(msg, AIMessage):
            # Reconstruct AssistantMessage with tool_calls and metadata
            tool_use_blocks = _reconstruct_tool_use_blocks(msg)
            usage = _reconstruct_usage(msg)
            stop_reason = msg.response_metadata.get("stop_reason", "end_turn")
            model = msg.response_metadata.get("model", "")

            result.append(create_assistant_message(
                content=_reconstruct_assistant_content(msg),
                usage=usage,
                stop_reason=stop_reason,
            ))
            # Set model if available
            if model and result:
                result[-1].model = model

        elif isinstance(msg, SystemMessage):
            result.append(InternalSystemMessage(content=msg.content))

        elif isinstance(msg, ToolMessage):
            # ToolMessage maps to a UserMessage with ToolResultBlock
            from cc.models.content_blocks import ToolResultBlock, ToolResultContent
            from cc.models.messages import UserMessage as InternalUserMessage

            content = msg.content
            is_error = getattr(msg, "status", None) == "error"

            if isinstance(content, str):
                result_blocks = [ToolResultBlock(
                    tool_use_id=msg.tool_call_id,
                    content=content,
                    is_error=is_error,
                )]
            else:
                # Rich content
                result_blocks = [ToolResultBlock(
                    tool_use_id=msg.tool_call_id,
                    content=_convert_tool_result_content(content),
                    is_error=is_error,
                )]

            result.append(InternalUserMessage(content=result_blocks))

        else:
            logger.warning("Unknown LangChain message type: %s", type(msg).__name__)

    return result


def to_tool_message(tool_call_id: str, result: Any) -> ToolMessage:
    """Convert a ToolResult to a LangChain ToolMessage.

    Preserves rich content (images, structured blocks) when present.
    """
    content = result.content if hasattr(result, "content") else str(result)
    is_error = getattr(result, "is_error", False)

    return ToolMessage(
        content=content,
        tool_call_id=tool_call_id,
        status="error" if is_error else "tool",
        name=getattr(result, "name", None),
    )


def prepare_model_messages(messages: list[BaseMessage], system_prompt: str) -> list[BaseMessage]:
    """Prepare messages for model invocation.

    Adds system prompt and normalizes the message sequence.
    """
    from cc.models.messages import normalize_messages_for_api
    from cc.langgraph.adapters import to_internal_messages

    # Convert to internal format for normalization
    internal = to_internal_messages(messages)

    # Use existing normalization logic
    api_dicts = normalize_messages_for_api(internal)

    # Convert back to LangChain messages
    result = [SystemMessage(content=system_prompt)]
    for d in api_dicts:
        role = d.get("role", "")
        content = d.get("content", "")
        if role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            result.append(AIMessage(content=content))

    return result


def to_internal_messages(lc_messages: list[BaseMessage]) -> list[Any]:
    """Convert LangChain messages to internal message format.

    Alias for from_lc_messages for clarity.
    """
    return from_lc_messages(lc_messages)


def from_internal_messages(internal_messages: list[Any]) -> list[BaseMessage]:
    """Convert internal messages to LangChain message format.

    Alias for to_lc_messages for clarity.
    """
    return to_lc_messages(internal_messages)


# --- Private helper functions ---


def _convert_user_content_blocks(blocks: list[Any]) -> str | list[dict]:
    """Convert internal UserContentBlock list to LangChain format."""
    result: list[dict] = []
    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            return block.text  # Simple text, return as string
        elif block_type == "tool_result":
            # ToolResultBlock -> will be handled separately
            pass
        elif block_type == "image":
            result.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": block.source.media_type,
                    "data": block.source.data,
                },
            })
    return result if result else str(blocks)


def _convert_assistant_content(blocks: list[Any]) -> str | list[dict]:
    """Convert internal AssistantContentBlock list to LangChain AIMessage content."""
    text_parts: list[str] = []
    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text_parts.append(block.text)
        elif block_type == "thinking":
            text_parts.append(f"<thinking>{block.thinking}</thinking>")
        elif block_type == "redacted_thinking":
            pass  # Redacted thinking is not displayable

    return "\n".join(text_parts) if text_parts else ""


def _extract_tool_calls(msg: Any) -> list[dict]:
    """Extract tool_calls from an internal AssistantMessage."""
    tool_calls = []
    content = msg.content if isinstance(msg.content, list) else []
    for block in content:
        if getattr(block, "type", None) == "tool_use":
            tool_calls.append({
                "id": block.id,
                "name": block.name,
                "args": block.input,
                "type": "tool_call",
            })
    return tool_calls


def _extract_additional_kwargs(msg: Any) -> dict:
    """Extract additional kwargs (thinking blocks, etc.) from AssistantMessage."""
    kwargs: dict[str, Any] = {}
    thinking_blocks = []
    content = msg.content if isinstance(msg.content, list) else []
    for block in content:
        if getattr(block, "type", None) == "thinking":
            thinking_blocks.append({
                "type": "thinking",
                "thinking": block.thinking,
                "signature": block.signature,
            })
        elif getattr(block, "type", None) == "redacted_thinking":
            thinking_blocks.append({
                "type": "redacted_thinking",
                "data": block.data,
            })
    if thinking_blocks:
        kwargs["thinking_blocks"] = thinking_blocks
    return kwargs


def _extract_response_metadata(msg: Any) -> dict:
    """Extract response metadata (usage, stop_reason, model) from AssistantMessage."""
    metadata: dict[str, Any] = {}
    if hasattr(msg, "stop_reason") and msg.stop_reason:
        metadata["stop_reason"] = msg.stop_reason
    if hasattr(msg, "model") and msg.model:
        metadata["model"] = msg.model
    if hasattr(msg, "usage") and msg.usage:
        usage = msg.usage
        metadata["usage"] = {
            "input_tokens": getattr(usage, "input_tokens", 0),
            "output_tokens": getattr(usage, "output_tokens", 0),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
        }
    return metadata


def _reconstruct_tool_use_blocks(msg: AIMessage) -> list[Any]:
    """Reconstruct ToolUseBlock list from AIMessage.tool_calls."""
    from cc.models.content_blocks import ToolUseBlock

    return [
        ToolUseBlock(id=tc["id"], name=tc["name"], input=tc["args"])
        for tc in msg.tool_calls
    ]


def _reconstruct_usage(msg: AIMessage) -> Any:
    """Reconstruct Usage dataclass from AIMessage response_metadata."""
    from cc.models.messages import Usage

    usage_dict = msg.response_metadata.get("usage", {})
    return Usage(
        input_tokens=usage_dict.get("input_tokens", 0),
        output_tokens=usage_dict.get("output_tokens", 0),
        cache_creation_input_tokens=usage_dict.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=usage_dict.get("cache_read_input_tokens", 0),
    )


def _reconstruct_assistant_content(msg: AIMessage) -> list[Any]:
    """Reconstruct internal AssistantContentBlock list from AIMessage."""
    from cc.models.content_blocks import TextBlock, ToolUseBlock

    blocks: list[Any] = []

    # Text content
    if msg.content:
        blocks.append(TextBlock(text=msg.content))

    # Tool use blocks
    for tc in msg.tool_calls:
        blocks.append(ToolUseBlock(id=tc["id"], name=tc["name"], input=tc["args"]))

    # Thinking blocks from additional_kwargs
    thinking_blocks = msg.additional_kwargs.get("thinking_blocks", [])
    from cc.models.content_blocks import ThinkingBlock, RedactedThinkingBlock

    thinking_list: list[Any] = []
    for tb in thinking_blocks:
        if tb.get("type") == "thinking":
            thinking_list.append(ThinkingBlock(thinking=tb["thinking"], signature=tb["signature"]))
        elif tb.get("type") == "redacted_thinking":
            thinking_list.append(RedactedThinkingBlock(data=tb["data"]))

    # Thinking blocks come before text/tool blocks
    return thinking_list + blocks


def _convert_tool_result_content(content: Any) -> str | list[Any]:
    """Convert ToolMessage content to internal ToolResultBlock content format."""
    if isinstance(content, str):
        return content
    # List of dicts (rich content)
    from cc.models.content_blocks import ToolResultContent

    result: list[Any] = []
    for block in content:
        if isinstance(block, dict):
            block_type = block.get("type", "")
            if block_type == "text":
                result.append(ToolResultContent(type="text", text=block.get("text", "")))
            elif block_type == "image":
                source = block.get("source", {})
                result.append(ToolResultContent(
                    type="image",
                    source=source,
                ))
    return result if result else str(content)
