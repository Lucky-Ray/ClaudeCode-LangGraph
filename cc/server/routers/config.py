"""Configuration endpoint — view and update runtime settings.

Endpoints:
    GET  /api/config   Get current configuration
    POST /api/config   Update configuration (model, api_key, base_url, etc.)
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from cc.config import get_config as get_runtime_config, load_gateway_models, get_context_window
from cc.langgraph.chat_model import create_chat_model
from cc.langgraph.prompts import build_system_messages
from cc.server.dependencies import AppState, get_app_state
from cc.server.models import AppConfigResponse, UpdateConfigRequest

logger = logging.getLogger(__name__)

router = APIRouter()


async def _build_config_response(state: AppState) -> AppConfigResponse:
    gateway_models = load_gateway_models()
    base_models = gateway_models if gateway_models else [
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-20250514",
    ]
    runtime_cfg = get_runtime_config()
    docker_available: bool | None = None
    docker_error: str | None = None
    if runtime_cfg.bash_backend == "docker":
        from cc.tools.bash.backend import probe_docker_available
        docker_available, docker_error = await probe_docker_available()
    from cc.tools.bash.backend import assess_sandbox_readiness
    readiness = await assess_sandbox_readiness(runtime_cfg)

    return AppConfigResponse(
        model=state.model,
        api_key_set=bool(state.api_key),
        base_url=state.base_url if hasattr(state, "base_url") else None,
        max_tokens=state.max_tokens if hasattr(state, "max_tokens") else 16384,
        context_window=get_context_window(state.model),
        max_turns=state.max_turns if hasattr(state, "max_turns") else 50,
        cwd=state.cwd,
        tool_artifact_threshold_bytes=runtime_cfg.tool_artifact_threshold_bytes,
        tool_artifact_dir=runtime_cfg.tool_artifact_dir,
        bash_backend=runtime_cfg.bash_backend,
        bash_sandbox_allowed_commands=runtime_cfg.bash_sandbox_allowed_commands,
        bash_sandbox_denied_commands=runtime_cfg.bash_sandbox_denied_commands,
        bash_sandbox_max_timeout_ms=runtime_cfg.bash_sandbox_max_timeout_ms,
        bash_sandbox_use_temp_workdir=runtime_cfg.bash_sandbox_use_temp_workdir,
        bash_sandbox_inherit_cwd=runtime_cfg.bash_sandbox_inherit_cwd,
        bash_sandbox_scrub_proxy_env=runtime_cfg.bash_sandbox_scrub_proxy_env,
        bash_docker_available=docker_available,
        bash_docker_error=docker_error,
        bash_docker_image=runtime_cfg.bash_docker_image,
        bash_docker_network=runtime_cfg.bash_docker_network,
        bash_docker_memory=runtime_cfg.bash_docker_memory,
        bash_docker_cpus=runtime_cfg.bash_docker_cpus,
        bash_docker_hardened=readiness.hardened,
        sandbox_readiness_status=readiness.status,
        sandbox_readiness_reasons=list(readiness.reasons),
        structured_final_output_enabled=runtime_cfg.structured_final_output_enabled,
        final_output_audit_enabled=runtime_cfg.final_output_audit_enabled,
        available_models=base_models + state.custom_models,
        custom_models=state.custom_models,
    )


@router.get("", response_model=AppConfigResponse)
async def get_config(state: AppState = Depends(get_app_state)) -> AppConfigResponse:
    """Get current application configuration.

    The API key is never exposed — only whether it is set.
    """
    return await _build_config_response(state)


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

    # Update working directory — requires rebuilding tools, graph, and system prompt
    if req.cwd and req.cwd != state.cwd:
        from pathlib import Path as _Path

        new_cwd = str(_Path(req.cwd).resolve())
        if not _Path(new_cwd).is_dir():
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=f"Directory not found: {new_cwd}")

        state.cwd = new_cwd

        # Rebuild tools with new cwd
        from cc.langgraph.tools import build_tool_list
        from cc.tools.bash.backend import create_bash_backend_from_config
        cfg = get_runtime_config()
        state.tools = build_tool_list(
            cwd=new_cwd,
            call_model_factory=state.call_model_factory,
            model=state.model,
            a2a_known_agents=cfg.a2a_known_agents,
            memory_search_enabled=cfg.memory_search_enabled,
            bash_backend=create_bash_backend_from_config(cfg),
        )

        # Rebuild graph with new tools
        from cc.langgraph.graph import build_agent_graph
        state.graph = build_agent_graph(tools=state.tools, checkpointer=state.checkpointer)

        # Rebuild system prompt for new cwd (different CLAUDE.md, memory, etc.)
        from cc.prompts.claudemd import load_claude_md
        from cc.langgraph.prompts import build_system_messages
        claude_md = load_claude_md(new_cwd)
        system_msgs = build_system_messages(cwd=new_cwd, model=state.model, claude_md_content=claude_md)
        from cc.langgraph.prompts import system_prompt_sections_from_messages
        from cc.prompts.cache_boundary import join_prompt_sections
        cacheable, dynamic = system_prompt_sections_from_messages(system_msgs)
        state.system_prompt = join_prompt_sections(cacheable, dynamic)
        state.system_prompt_cacheable = cacheable
        state.system_prompt_dynamic = dynamic

        logger.info("cwd updated to %s (rebuilt tools, graph, system_prompt)", new_cwd)

    # Add custom model if provided
    if req.add_custom_model and req.add_custom_model not in state.custom_models:
        state.custom_models.append(req.add_custom_model)
        logger.info("Custom model added: %s", req.add_custom_model)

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

        def call_model_factory(model_name: str = state.model, max_tokens: int = max_tokens):
            return create_chat_model(
                api_key=api_key,
                model=model_name,
                base_url=base_url_val,
                max_tokens=max_tokens,
            )

        state.call_model_factory = call_model_factory

        # Rebuild tools (some tools reference the model factory)
        from cc.langgraph.tools import build_tool_list
        from cc.tools.bash.backend import create_bash_backend_from_config
        cfg = get_runtime_config()

        state.tools = build_tool_list(
            cwd=state.cwd,
            call_model_factory=call_model_factory,
            model=state.model,
            a2a_known_agents=cfg.a2a_known_agents,
            memory_search_enabled=cfg.memory_search_enabled,
            bash_backend=create_bash_backend_from_config(cfg),
        )

        # Rebuild graph with new tools
        from cc.langgraph.graph import build_agent_graph

        state.graph = build_agent_graph(tools=state.tools, checkpointer=state.checkpointer)

        # Rebuild system prompt for new model
        from cc.prompts.claudemd import load_claude_md

        claude_md = load_claude_md(state.cwd)
        system_msgs = build_system_messages(cwd=state.cwd, model=state.model, claude_md_content=claude_md)
        from cc.langgraph.prompts import system_prompt_sections_from_messages
        from cc.prompts.cache_boundary import join_prompt_sections
        cacheable, dynamic = system_prompt_sections_from_messages(system_msgs)
        state.system_prompt = join_prompt_sections(cacheable, dynamic)
        state.system_prompt_cacheable = cacheable
        state.system_prompt_dynamic = dynamic

        logger.info("Model switched to %s (rebuilt chat_model, tools, graph, system_prompt)", req.model)

    return await _build_config_response(state)
