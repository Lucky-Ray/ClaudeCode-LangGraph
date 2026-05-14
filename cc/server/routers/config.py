"""Configuration endpoint — view and update runtime settings.

Endpoints:
    GET  /api/config   Get current configuration
    POST /api/config   Update configuration (model, api_key, base_url, etc.)
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from cc.langgraph.chat_model import create_chat_model
from cc.langgraph.prompts import build_system_messages
from cc.server.dependencies import AppState, get_app_state
from cc.server.models import AppConfigResponse, UpdateConfigRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("", response_model=AppConfigResponse)
async def get_config(state: AppState = Depends(get_app_state)) -> AppConfigResponse:
    """Get current application configuration.

    The API key is never exposed — only whether it is set.
    """
    return AppConfigResponse(
        model=state.model,
        api_key_set=bool(state.api_key),
        base_url=state.base_url if hasattr(state, "base_url") else None,
        max_tokens=state.max_tokens if hasattr(state, "max_tokens") else 16384,
        max_turns=state.max_turns if hasattr(state, "max_turns") else 50,
        cwd=state.cwd,
    )


@router.post("", response_model=AppConfigResponse)
async def update_config(
    req: UpdateConfigRequest,
    state: AppState = Depends(get_app_state),
) -> AppConfigResponse:
    """Update application configuration at runtime.

    Supports:
    - model: Switch the Claude model (rebuilds chat_model + graph)
    - api_key: Set or update the API key (rebuilds chat_model + graph)
    - base_url: Set a proxy/compatible API base URL
    - max_tokens: Change default max output tokens
    - max_turns: Change maximum agent loop iterations
    """
    # Update API key if provided
    if req.api_key:
        state.api_key = req.api_key
        logger.info("API key updated")

    # Update base_url if provided
    if req.base_url is not None:
        state.base_url = req.base_url  # type: ignore[attr-defined]
        logger.info("base_url updated to %s", req.base_url)

    # Update max_tokens
    if req.max_tokens is not None:
        state.max_tokens = req.max_tokens  # type: ignore[attr-defined]
        logger.info("max_tokens updated to %d", req.max_tokens)

    # Update max_turns
    if req.max_turns is not None:
        state.max_turns = req.max_turns  # type: ignore[attr-defined]
        logger.info("max_turns updated to %d", req.max_turns)

    # Update model (requires rebuilding chat_model + graph)
    if req.model and req.model != state.model:
        state.model = req.model

        # Rebuild chat_model with current api_key
        base_url = getattr(state, "base_url", None)
        max_tokens = getattr(state, "max_tokens", 16384)
        state.chat_model = create_chat_model(
            api_key=state.api_key,
            model=state.model,
            base_url=base_url,
            max_tokens=max_tokens,
        )

        # Rebuild call_model_factory
        api_key = state.api_key
        base_url_val = base_url

        def call_model_factory(model_name: str = state.model, max_tokens_val: int = max_tokens):
            return create_chat_model(
                api_key=api_key,
                model=model_name,
                base_url=base_url_val,
                max_tokens=max_tokens_val,
            )

        state.call_model_factory = call_model_factory

        # Rebuild tools (some tools reference the model factory)
        from cc.langgraph.tools import build_tool_list

        state.tools = build_tool_list(
            cwd=state.cwd,
            call_model_factory=call_model_factory,
            model=state.model,
        )

        # Rebuild graph with new tools
        from cc.langgraph.graph import build_agent_graph

        state.graph = build_agent_graph(tools=state.tools, checkpointer=state.checkpointer)

        # Rebuild system prompt for new model
        from cc.prompts.claudemd import load_claude_md

        claude_md = load_claude_md(state.cwd)
        system_msgs = build_system_messages(cwd=state.cwd, model=state.model, claude_md_content=claude_md)
        state.system_prompt = "\n\n".join(m.content for m in system_msgs)

        logger.info("Model switched to %s (rebuilt chat_model, tools, graph, system_prompt)", req.model)

    return AppConfigResponse(
        model=state.model,
        api_key_set=bool(state.api_key),
        base_url=getattr(state, "base_url", None),
        max_tokens=getattr(state, "max_tokens", 16384),
        max_turns=getattr(state, "max_turns", 50),
        cwd=state.cwd,
    )
