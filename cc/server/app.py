"""FastAPI application factory for the ClaudeCode-LangGraph web server.

Reuses the exact same wiring logic as _run_repl_langgraph() in cc/main.py:
    - _get_api_key() → API key
    - create_chat_model() → ChatAnthropic instance
    - build_tool_list() → CCBaseTool list
    - MemorySaver() → checkpointer
    - build_agent_graph() → compiled StateGraph
    - build_system_messages() → system prompt text

The server is a thin HTTP adapter — it does not re-implement any
agent logic, only bridges stream_graph_events() to SSE.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from cc.server.dependencies import AppState
from cc.server.routers import a2a, artifacts, config, history, query, sessions, ws

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize shared state on startup.

    If no API key is found, the server still starts (so users can
    configure the key via POST /api/config), but query endpoints
    will return 503 until a key is set.
    """
    from cc.bootstrap import bootstrap
    from cc.langgraph.chat_model import create_chat_model
    from cc.langgraph.checkpointer import JsonlSaver
    from cc.langgraph.graph import build_agent_graph
    from cc.langgraph.prompts import build_system_messages
    from cc.langgraph.tools import build_tool_list
    from cc.main import _get_api_key
    from cc.prompts.claudemd import load_claude_md
    from cc.tools.bash.backend import create_bash_backend_from_config

    bootstrap()  # Initialize config, tracing, logging

    cwd = getattr(app.state, "_cwd", None) or os.environ.get("CC_SERVER_CWD") or str(Path.cwd())
    api_key = _get_api_key() or ""

    from cc.config import get_config
    cfg = get_config()
    model = cfg.model
    base_url = cfg.base_url
    max_tokens = cfg.max_tokens
    max_turns = cfg.max_turns

    # Build graph only if we have an API key; otherwise use a placeholder
    if api_key:
        chat_model = create_chat_model(api_key=api_key, model=model, base_url=base_url, max_tokens=max_tokens)

        def call_model_factory(model_name: str = model, max_tokens: int = max_tokens):
            return create_chat_model(api_key=api_key, model=model_name, base_url=base_url, max_tokens=max_tokens)

        tools = build_tool_list(
            cwd=cwd,
            call_model_factory=call_model_factory,
            model=model,
            a2a_known_agents=cfg.a2a_known_agents,
            memory_search_enabled=cfg.memory_search_enabled,
            bash_backend=create_bash_backend_from_config(cfg),
        )
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
        from cc.bootstrap import get_guard_policy
        guard_policy = get_guard_policy()
        graph = build_agent_graph(tools=tools, checkpointer=checkpointer, guard_policy=guard_policy)

        claude_md = load_claude_md(cwd)
        from cc.cache.prompt_hash import collect_claude_md_paths, compute_file_hash
        from cc.main import _build_prompt_cache, _compute_claude_md_hash
        prompt_cache = _build_prompt_cache(cwd)
        claude_md_hash = _compute_claude_md_hash(cwd)
        system_msgs = build_system_messages(
            cwd=cwd, model=model, claude_md_content=claude_md,
            prompt_cache=prompt_cache, claude_md_file_hash=claude_md_hash,
            rag_memory_mode=cfg.rag_memory_mode,
        )
        from cc.langgraph.prompts import system_prompt_sections_from_messages
        from cc.prompts.cache_boundary import join_prompt_sections
        cacheable, dynamic = system_prompt_sections_from_messages(system_msgs)
        system_text = join_prompt_sections(cacheable, dynamic)

        logger.info("Server initialized: model=%s, cwd=%s, tools=%d", model, cwd, len(tools))
    else:
        chat_model = None
        call_model_factory = None
        tools = []
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
        graph = None
        system_text = ""
        cacheable = ""
        dynamic = ""
        logger.warning("No API key found — server started but query endpoints are disabled. Configure via POST /api/config")

    app.state.app_state = AppState(
        graph=graph,
        checkpointer=checkpointer,
        system_prompt=system_text,
        system_prompt_cacheable=cacheable if chat_model else "",
        system_prompt_dynamic=dynamic if chat_model else "",
        tools=tools,
        chat_model=chat_model,
        call_model_factory=call_model_factory,
        cwd=cwd,
        model=model,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        max_turns=max_turns,
        rag_memory_mode=cfg.rag_memory_mode,
        rag_memory_k=cfg.rag_memory_k,
        rag_memory_min_score=cfg.rag_memory_min_score,
        rag_memory_max_tokens=cfg.rag_memory_max_tokens,
        rag_query_window=cfg.rag_query_window,
        rag_retrieval_strategy=cfg.rag_retrieval_strategy,
        rag_use_rerank=cfg.rag_use_rerank,
        rag_max_hops=cfg.rag_max_hops,
        rag_agentic_plan_enabled=cfg.rag_agentic_plan_enabled,
        rag_llm_planner_enabled=cfg.rag_llm_planner_enabled,
        prompt_upstream_cache_enabled=cfg.prompt_upstream_cache_enabled,
        experience_retrieval_strategy=cfg.experience_retrieval_strategy,
        heartbeat_enabled=cfg.heartbeat_enabled,
        heartbeat_interval_seconds=cfg.heartbeat_interval_seconds,
        user_id=cfg.user_id,
        scope_strategy=cfg.scope_strategy,
        session_recording_mode=cfg.session_recording_mode,
    )

    heartbeat_scheduler = None
    if cfg.heartbeat_enabled:
        from cc.memory.scope import build_scope
        from cc.scheduler.heartbeat import HeartbeatScheduler

        heartbeat_scheduler = HeartbeatScheduler(interval_seconds=cfg.heartbeat_interval_seconds)
        heartbeat_scheduler.start(scope=build_scope(cfg.user_id, cwd))
        app.state.heartbeat_scheduler = heartbeat_scheduler
        logger.info(
            "Heartbeat scheduler started (interval=%ss)",
            cfg.heartbeat_interval_seconds,
        )

    yield

    if heartbeat_scheduler is not None:
        await heartbeat_scheduler.stop()
    logger.info("Server shutting down")


def create_app(cwd: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        cwd: Working directory for the agent. Defaults to Path.cwd().
    """
    app = FastAPI(
        title="ClaudeCode-LangGraph",
        version="0.1.0",
        description="Web API for the ClaudeCode-LangGraph agent runtime",
        lifespan=lifespan,
        redirect_slashes=False,  # Avoid 307 redirects that break fetch() proxy
    )

    # Store cwd for lifespan to pick up
    app.state._cwd = cwd  # type: ignore[attr-defined]

    # CORS for development (frontend on port 5173)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # User ID middleware (extracts X-User-Id header for multi-tenant scope)
    from cc.config import get_config
    from cc.server.middleware import UserIdMiddleware
    _cfg = get_config()
    app.add_middleware(UserIdMiddleware, default_user_id=_cfg.user_id)

    # Request tracing middleware (adds X-Request-ID + span)
    from cc.server.middleware import RequestTracingMiddleware
    app.add_middleware(RequestTracingMiddleware)

    # Mount routers
    app.include_router(sessions.router, prefix="/api/sessions", tags=["sessions"])
    app.include_router(query.router, prefix="/api/query", tags=["query"])
    app.include_router(history.router, prefix="/api/history", tags=["history"])
    app.include_router(config.router, prefix="/api/config", tags=["config"])
    app.include_router(artifacts.router, prefix="/api/artifacts", tags=["artifacts"])
    app.include_router(ws.router, tags=["websocket"])
    app.include_router(a2a.router, tags=["a2a"])
    from cc.server.routers import audit
    app.include_router(audit.router, prefix="/api/audit", tags=["audit"])
    from cc.server.routers import self_improve
    app.include_router(self_improve.router, prefix="/api/self-improve", tags=["self-improve"])

    # Health check endpoint (no prefix — top-level)
    @app.get("/health", tags=["system"])
    async def health():
        """Health check for load balancers and monitoring."""
        from cc.config import get_config
        cfg = get_config()
        return {
            "status": "ok",
            "model": cfg.model,
            "tracing": cfg.tracing_enabled,
        }

    # Agent card — service discovery (inspired by NS/.well-known/agent-card.json)
    @app.get("/.well-known/agent-card.json", tags=["system"])
    async def agent_card(request: Request):
        """Agent card for service discovery — reflects live tools + skills."""
        from cc.config import get_config
        from cc.server.agent_card import (
            build_agent_card,
            gather_skill_names,
            gather_tool_names,
        )

        cfg = get_config()
        state = getattr(request.app.state, "app_state", None)
        tool_names = gather_tool_names(getattr(state, "tools", None)) if state else []
        cwd = getattr(state, "cwd", None) or str(Path.cwd())
        skill_names = gather_skill_names(cwd)
        return build_agent_card(cfg, tool_names=tool_names, skill_names=skill_names)

    # Production: serve built frontend from web/dist/
    # Note: mount() at "/" would intercept /api/* routes, so we only mount
    # static files as a catch-all AFTER all API routes are registered.
    # FastAPI checks include_router routes before mount sub-apps, but only
    # if the mount path doesn't shadow them. Using a dedicated SPA fallback
    # approach instead.
    _try_mount_spa(app)

    return app


def _try_mount_spa(app: FastAPI) -> None:
    """Mount SPA static files for production if web/dist/ exists.

    Serves /assets/* directly, and uses a middleware to catch non-API
    GET requests and return index.html (SPA client-side routing).
    """
    dist_dir = Path(__file__).parent.parent.parent / "web" / "dist"
    if not dist_dir.is_dir():
        return

    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.requests import Request
    from starlette.responses import Response

    # Serve static assets (JS, CSS, etc.) via mount
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    index_html = str(dist_dir / "index.html")

    @app.middleware("http")
    async def spa_middleware(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        """Catch non-API GET requests and serve the SPA index.html."""
        response = await call_next(request)
        # If the route was not found (404) and it's a GET for a non-API path,
        # serve index.html for SPA client-side routing
        if (
            response.status_code == 404
            and request.method == "GET"
            and not request.url.path.startswith("/api")
            and not request.url.path.startswith("/docs")
            and not request.url.path.startswith("/openapi")
        ):
            return FileResponse(index_html)
        return response

    logger.info("SPA frontend mounted from %s", dist_dir)
