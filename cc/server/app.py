"""FastAPI application factory for the ClaudeCode-LangGraph web server.

Reuses the exact same wiring logic as _run_repl_langgraph() in cc/main.py:
    - _get_api_key() → API key
    - create_chat_model() → ChatAnthropic instance
    - build_tool_list() → CCBaseTool list
    - JsonlSaver() → checkpointer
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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cc.server.dependencies import AppState
from cc.server.routers import config, history, query, sessions

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize shared state on startup.

    If no API key is found, the server still starts (so users can
    configure the key via POST /api/config), but query endpoints
    will return 503 until a key is set.
    """
    from cc.langgraph.chat_model import create_chat_model
    from cc.langgraph.checkpointer import JsonlSaver
    from cc.langgraph.graph import build_agent_graph
    from cc.langgraph.prompts import build_system_messages
    from cc.langgraph.tools import build_tool_list
    from cc.main import _get_api_key
    from cc.prompts.claudemd import load_claude_md

    cwd = getattr(app.state, "_cwd", None) or str(Path.cwd())
    api_key = _get_api_key() or ""
    model = "claude-sonnet-4-20250514"
    base_url = os.environ.get("ANTHROPIC_BASE_URL") or None
    max_tokens = int(os.environ.get("CC_MAX_TOKENS", "16384"))
    max_turns = int(os.environ.get("CC_MAX_TURNS", "50"))

    # Build graph only if we have an API key; otherwise use a placeholder
    if api_key:
        chat_model = create_chat_model(api_key=api_key, model=model, base_url=base_url, max_tokens=max_tokens)

        def call_model_factory(model_name: str = model, max_tokens_val: int = max_tokens):
            return create_chat_model(api_key=api_key, model=model_name, base_url=base_url, max_tokens=max_tokens_val)

        tools = build_tool_list(cwd=cwd, call_model_factory=call_model_factory, model=model)
        checkpointer = JsonlSaver()
        graph = build_agent_graph(tools=tools, checkpointer=checkpointer)

        claude_md = load_claude_md(cwd)
        system_msgs = build_system_messages(cwd=cwd, model=model, claude_md_content=claude_md)
        system_text = "\n\n".join(m.content for m in system_msgs)

        logger.info("Server initialized: model=%s, cwd=%s, tools=%d", model, cwd, len(tools))
    else:
        chat_model = None
        call_model_factory = None
        tools = []
        checkpointer = JsonlSaver()
        graph = None
        system_text = ""
        logger.warning("No API key found — server started but query endpoints are disabled. Configure via POST /api/config")

    app.state.app_state = AppState(
        graph=graph,
        checkpointer=checkpointer,
        system_prompt=system_text,
        tools=tools,
        chat_model=chat_model,
        call_model_factory=call_model_factory,
        cwd=cwd,
        model=model,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        max_turns=max_turns,
    )

    yield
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

    # Mount routers
    app.include_router(sessions.router, prefix="/api/sessions", tags=["sessions"])
    app.include_router(query.router, prefix="/api/query", tags=["query"])
    app.include_router(history.router, prefix="/api/history", tags=["history"])
    app.include_router(config.router, prefix="/api/config", tags=["config"])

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
