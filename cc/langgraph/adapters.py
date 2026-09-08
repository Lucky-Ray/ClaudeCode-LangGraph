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

from cc.prompts.cache_boundary import join_prompt_sections, split_prompt_at_boundary, strip_cache_control_markers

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
                # Check if this is a tool result message (saved from ToolMessage)
                tool_result_blocks = [b for b in content if getattr(b, "type", None) == "tool_result"]
                if tool_result_blocks:
                    for trb in tool_result_blocks:
                        tm_content = _tool_result_content_to_str(trb.content)
                        result.append(ToolMessage(
                            content=tm_content,
                            tool_call_id=trb.tool_use_id,
                            status="error" if trb.is_error else "success",
                        ))
                    # Also emit any text blocks as HumanMessage
                    text_blocks = [b for b in content if getattr(b, "type", None) == "text"]
                    if text_blocks:
                        result.append(HumanMessage(content=" ".join(b.text for b in text_blocks)))
                else:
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
        status="error" if is_error else "success",
        name=getattr(result, "name", None),
    )


def prepare_model_messages(
    messages: list[BaseMessage],
    system_prompt: str,
    *,
    system_prompt_cacheable: str | None = None,
    system_prompt_dynamic: str | None = None,
    enable_upstream_cache: bool = True,
) -> list[BaseMessage]:
    """Prepare messages for model invocation.

    Adds system prompt and normalizes the message sequence.
    When cacheable/dynamic sections are provided, emits Anthropic-style
    cache_control on the stable prefix (OpenClaw / Hermes alignment).
    """
    cacheable = (system_prompt_cacheable or "").strip()
    dynamic = (system_prompt_dynamic or "").strip()
    if not cacheable and not dynamic:
        cacheable, dynamic = split_prompt_at_boundary(system_prompt)
        if not dynamic and system_prompt.strip():
            cacheable = system_prompt.strip()

    result: list[BaseMessage] = []
    if enable_upstream_cache and cacheable:
        blocks: list[dict[str, object]] = [
            {
                "type": "text",
                "text": cacheable,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        if dynamic:
            blocks.append({"type": "text", "text": dynamic})
        result.append(SystemMessage(content=blocks))
    else:
        joined = join_prompt_sections(cacheable, dynamic) if dynamic else cacheable
        result.append(SystemMessage(content=joined or system_prompt))

    for msg in strip_cache_control_markers(messages):
        if isinstance(msg, SystemMessage):
            # Skip system messages — we already added one
            continue
        # Ensure content is a plain string for API compatibility
        if isinstance(msg, AIMessage) and isinstance(msg.content, list):
            # Extract text from list[dict] content blocks (Fireworks format)
            text_parts = []
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            result.append(AIMessage(
                content=" ".join(text_parts) if text_parts else "",
                tool_calls=msg.tool_calls,
                additional_kwargs=msg.additional_kwargs,
                response_metadata=msg.response_metadata,
            ))
        else:
            result.append(msg)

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


def _tool_result_content_to_str(content: str | list[Any]) -> str:
    """Convert ToolResultBlock.content back to a plain string for ToolMessage."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if hasattr(item, "text") and item.text:
            parts.append(item.text)
    return "\n".join(parts) if parts else str(content)


def _convert_assistant_content(blocks: list[Any]) -> str | list[dict]:
    """Convert internal AssistantContentBlock list to LangChain AIMessage content.

    Handles both internal block objects (TextBlock, ThinkingBlock) and
    raw dicts from compatible APIs (Fireworks etc.) where AIMessage.content
    is list[dict] with {'type': 'text', 'text': ...} or {'type': 'thinking', ...}.
    """
    text_parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type == "text":
                text_parts.append(block.get("text", ""))
            elif block_type == "thinking":
                text_parts.append(f"<thinking>{block.get('thinking', '')}</thinking>")
            elif block_type == "redacted_thinking":
                pass
        else:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(block.text)
            elif block_type == "thinking":
                text_parts.append(f"<thinking>{block.thinking}</thinking>")
            elif block_type == "redacted_thinking":
                pass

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
    """Reconstruct internal AssistantContentBlock list from AIMessage.

    Handles both str content (Anthropic native) and list[dict] content
    (Fireworks/compatible APIs).
    """
    from cc.models.content_blocks import TextBlock, ToolUseBlock

    blocks: list[Any] = []

    # Text/thinking content — str or list[dict]
    # Note: do NOT guard with `if msg.content:` — empty string "" is falsy
    # and would skip creating a TextBlock, producing AssistantMessage(content=[]).
    if isinstance(msg.content, str):
        blocks.append(TextBlock(text=msg.content))
    elif isinstance(msg.content, list):
        for item in msg.content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    blocks.append(TextBlock(text=item.get("text", "")))
                elif item.get("type") == "thinking":
                    from cc.models.content_blocks import ThinkingBlock
                    blocks.append(ThinkingBlock(thinking=item.get("thinking", ""), signature=item.get("signature", "")))
                elif item.get("type") == "redacted_thinking":
                    from cc.models.content_blocks import RedactedThinkingBlock
                    blocks.append(RedactedThinkingBlock(data=item.get("data", "")))

    # Tool use blocks
    for tc in msg.tool_calls:
        blocks.append(ToolUseBlock(id=tc["id"], name=tc["name"], input=tc["args"]))

    # Thinking blocks from additional_kwargs (Anthropic native format)
    thinking_blocks = msg.additional_kwargs.get("thinking_blocks", [])
    from cc.models.content_blocks import ThinkingBlock, RedactedThinkingBlock

    thinking_list: list[Any] = []
    for tb in thinking_blocks:
        if tb.get("type") == "thinking":
            thinking_list.append(ThinkingBlock(thinking=tb["thinking"], signature=tb["signature"]))
        elif tb.get("type") == "redacted_thinking":
            thinking_list.append(RedactedThinkingBlock(data=tb["data"]))

    # Thinking blocks come before text/tool blocks (only for additional_kwargs)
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
