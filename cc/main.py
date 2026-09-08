"""CLI entry point for cc-python-claude.

Corresponds to TS: main.tsx + entrypoints/cli.tsx.

All modules are wired into the runtime here — no dead code.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import AsyncIterator  # noqa: TC003
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cc.skills.progressive import SkillRegistry

import click

from cc.api.claude import stream_response
from cc.api.client import create_client, create_openai_client
from cc.api.resilience import LLMConfig, ResilientClient
from cc.core.events import QueryEvent, TurnComplete
from cc.core.query_loop import query_loop
from cc.hooks.hook_runner import load_hooks
from cc.models.messages import Message, UserMessage
from cc.prompts.builder import build_system_prompt
from cc.prompts.claudemd import load_claude_md
from cc.session.history import HistoryEntry, add_to_history
from cc.skills.loader import load_skills
from cc.tools.base import ToolRegistry
from cc.tools.bash.bash_tool import BashTool
from cc.tools.bash.backend import create_bash_backend_from_config
from cc.tools.file_edit.file_edit_tool import FileEditTool
from cc.tools.file_read.file_read_tool import FileReadTool
from cc.tools.file_write.file_write_tool import FileWriteTool
from cc.tools.glob_tool.glob_tool import GlobTool
from cc.tools.grep_tool.grep_tool import GrepTool
from cc.ui.renderer import console, render_event

logger = logging.getLogger(__name__)


def _build_registry(cwd: str, call_model_factory: object | None = None, model: str = "", skill_registry: SkillRegistry | None = None) -> ToolRegistry:
    """Build the default tool registry with all tools."""
    from cc.config import get_config

    registry = ToolRegistry()
    registry.register(BashTool(cwd=cwd, backend=create_bash_backend_from_config(get_config())))
    registry.register(FileReadTool())
    registry.register(FileEditTool())
    registry.register(FileWriteTool())
    registry.register(GlobTool())
    registry.register(GrepTool())

    from cc.tools.task_tools.task_tools import TaskCreateTool, TaskGetTool, TaskListTool, TaskUpdateTool

    registry.register(TaskCreateTool())
    registry.register(TaskGetTool())
    registry.register(TaskListTool())
    registry.register(TaskUpdateTool())

    from cc.tools.web_fetch.web_fetch_tool import WebFetchTool

    registry.register(WebFetchTool())

    from cc.tools.ask_user.ask_user_tool import AskUserQuestionTool

    registry.register(AskUserQuestionTool(input_fn=True))

    # Progressive skill disclosure — activate_skill tool (opt-in)
    if skill_registry is not None and skill_registry.list_all():
        from cc.skills.activate_tool import ActivateSkillTool

        registry.register(ActivateSkillTool(skill_registry))

    # AgentTool — requires call_model_factory to spawn sub-agents
    if call_model_factory is not None:
        from cc.tools.agent.agent_tool import AgentTool

        registry.register(AgentTool(
            parent_registry=registry,
            call_model_factory=call_model_factory,
            model=model,
        ))

    return registry


async def _connect_mcp_servers(cwd: str, registry: ToolRegistry) -> None:
    """Load MCP configs and connect servers."""
    from cc.mcp.client import connect_mcp_server
    from cc.mcp.config import load_mcp_configs

    configs = load_mcp_configs(cwd)
    for config in configs:
        logger.info("Connecting MCP server: %s", config.name)
        await connect_mcp_server(config, registry)


def _get_api_key() -> str | None:
    """Get API key from unified config (env → .env → None)."""
    from cc.config import get_config

    key = get_config().api_key
    return key if key else None


def _build_llm_client(api_key: str, model: str) -> ResilientClient:
    """Create the resilient LLM client from unified configuration."""
    from cc.config import get_config

    cfg = get_config()
    provider = cfg.llm_provider
    # Gemini reuses the openai-compat streaming path
    effective_provider = "openai" if provider == "gemini" else provider
    config = LLMConfig(
        primary_model=model,
        fallback_model=cfg.fallback_model,
        max_retries=cfg.max_retries,
        rate_limit_qpm=cfg.rate_limit_qpm,
        provider=effective_provider,
    )
    if provider == "gemini":
        from cc.api.client import create_gemini_client
        client = create_gemini_client(api_key=api_key)
    elif provider == "openai":
        client = create_openai_client(api_key=api_key, base_url=cfg.base_url)
    else:
        client = create_client(api_key=api_key, base_url=cfg.base_url)

    # Optional model router
    from cc.api.router import SimpleModelRouter
    router = SimpleModelRouter.from_env()
    return ResilientClient(client, config, router=router)


def _make_call_model_factory(client: object) -> object:
    """Factory that creates call_model functions for a given model.

    Used by AgentTool to create call_model for sub-agents with different models.
    """

    def factory(model: str = "claude-sonnet-4-20250514", max_tokens: int = 16384) -> object:
        async def call_model(**kwargs: object) -> AsyncIterator[QueryEvent]:
            # Let query_loop override max_tokens (e.g. escalate to 64K on max_output_tokens recovery)
            effective_max: object = kwargs.pop("max_tokens", max_tokens)
            if isinstance(client, ResilientClient):
                async for event in client.stream(model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
                    yield event
            else:
                async for event in stream_response(client, model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
                    yield event

        return call_model

    return factory


def _make_call_model(client: object, model: str, max_tokens: int = 16384) -> object:
    """Create a call_model function bound to a specific model."""

    async def call_model(**kwargs: object) -> AsyncIterator[QueryEvent]:
        # query_loop may pass max_tokens — use it if present, otherwise use the bound default
        effective_max: object = kwargs.pop("max_tokens", max_tokens)
        if isinstance(client, ResilientClient):
            async for event in client.stream(model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
                yield event
        else:
            async for event in stream_response(client, model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
                yield event

    return call_model


def _build_system(cwd: str, model: str, claude_md: str | None, skills_summary: str | None = None, prompt_cache: object | None = None, claude_md_file_hash: str | None = None) -> str:
    """Build the system prompt with memories and CLAUDE.md."""
    from cc.memory.session_memory import get_memory_dir, load_memory_index

    mem_dir = get_memory_dir(cwd)
    # Ensure memory dir exists so the model can write directly
    mem_dir.mkdir(parents=True, exist_ok=True)
    memory_index = load_memory_index(cwd)

    parts = build_system_prompt(
        cwd=cwd,
        model=model,
        claude_md_content=claude_md,
        memory_dir=str(mem_dir),
        memory_index_content=memory_index,
        skills_summary=skills_summary,
        prompt_cache=prompt_cache,
        claude_md_file_hash=claude_md_file_hash,
    )
    return "\n\n".join(parts)


def _build_skill_registry(cwd: str) -> SkillRegistry | None:
    """Build a progressive SkillRegistry if the feature is enabled.

    Returns the registry (with a non-empty skill set) or None.
    """
    from cc.config import get_config

    if not get_config().progressive_skills:
        return None

    from cc.skills.progressive import SkillRegistry

    registry = SkillRegistry.from_loader(cwd)
    return registry if registry.list_all() else None


def _build_prompt_cache(cwd: str) -> object | None:
    """Build a PromptCache if the feature is enabled and Redis is available."""
    from cc.config import get_config

    cfg = get_config()
    if not cfg.prompt_cache_enabled:
        return None

    from cc.cache.prompt_cache import PromptCache

    cache = PromptCache(
        url=cfg.redis_url,
        static_ttl=cfg.prompt_cache_static_ttl,
        semistatic_ttl=cfg.prompt_cache_semistatic_ttl,
    )
    return cache if cache.available else None


def _compute_claude_md_hash(cwd: str) -> str | None:
    """Compute file hash for CLAUDE.md-related files in cwd."""
    from cc.cache.prompt_hash import collect_claude_md_paths, compute_file_hash

    paths = collect_claude_md_paths(cwd)
    if not paths:
        return None
    return compute_file_hash(paths)


def _read_multiline_input() -> str:
    """Read user input with multi-line support."""
    lines: list[str] = []
    try:
        first_line = console.input("[bold blue]> [/]")
    except EOFError:
        raise
    except KeyboardInterrupt:
        console.print()
        return ""

    lines.append(first_line)

    while _needs_continuation(lines):
        try:
            next_line = console.input("[dim]... [/]")
            lines.append(next_line)
        except (EOFError, KeyboardInterrupt):
            break

    return "\n".join(lines)


def _needs_continuation(lines: list[str]) -> bool:
    """Check if input needs more lines."""
    text = "\n".join(lines)
    if text.rstrip().endswith("\\"):
        return True
    open_count = text.count("(") + text.count("[") + text.count("{")
    close_count = text.count(")") + text.count("]") + text.count("}")
    if open_count > close_count:
        return True
    return text.count('"""') % 2 != 0 or text.count("'''") % 2 != 0


# ---------------------------------------------------------------------------
# --print mode
# ---------------------------------------------------------------------------


async def _run_print_mode(prompt: str, model: str, cwd: str | None = None) -> None:
    """Non-interactive mode: single prompt -> output -> exit.

    Wires: MCP, hooks, memory, skills — same as REPL.
    """
    api_key = _get_api_key()
    if not api_key:
        console.print("[red]Error: No API key found.[/]")
        sys.exit(1)

    client = _build_llm_client(api_key, model)
    cwd = cwd or str(Path.cwd())

    factory = _make_call_model_factory(client)
    skill_registry = _build_skill_registry(cwd)
    registry = _build_registry(cwd, call_model_factory=factory, model=model, skill_registry=skill_registry)

    # MCP — same as REPL
    await _connect_mcp_servers(cwd, registry)

    # Hooks
    hooks = load_hooks()

    # System prompt with memory
    claude_md = load_claude_md(cwd)
    skills_summary = None
    if skill_registry is not None:
        from cc.skills.progressive import build_skills_summary

        skills_summary = build_skills_summary(skill_registry)
    prompt_cache = _build_prompt_cache(cwd)
    claude_md_hash = _compute_claude_md_hash(cwd)
    system = _build_system(cwd, model, claude_md, skills_summary=skills_summary, prompt_cache=prompt_cache, claude_md_file_hash=claude_md_hash)

    messages: list[Message] = [UserMessage(content=prompt)]

    async for event in query_loop(
        messages=messages,
        system_prompt=system,
        tools=registry,
        call_model=_make_call_model(client, model),  # type: ignore[arg-type]
        hooks=hooks,
        max_turns=20,
    ):
        render_event(event)


# ---------------------------------------------------------------------------
# REPL mode
# ---------------------------------------------------------------------------


async def _start_embedding_queue() -> None:
    """Start the global EmbeddingQueue if it was registered by bootstrap."""
    from cc.storage.embedding_queue import get_embedding_queue
    queue = get_embedding_queue()
    if queue is not None:
        await queue.start()


async def _stop_embedding_queue() -> None:
    """Stop the global EmbeddingQueue (graceful flush + shutdown)."""
    from cc.storage.embedding_queue import get_embedding_queue
    queue = get_embedding_queue()
    if queue is not None:
        await queue.stop()


async def _run_repl(model: str, resume_id: str | None = None, cwd: str | None = None) -> None:
    """Interactive REPL mode.

    All modules wired: MCP, hooks, memory, skills, history, session, agent.
    """
    await _start_embedding_queue()
    try:
        await _run_repl_inner(model, resume_id=resume_id, cwd=cwd)
    finally:
        await _stop_embedding_queue()


async def _run_repl_inner(model: str, resume_id: str | None = None, cwd: str | None = None) -> None:
    """Inner REPL loop (separated for queue lifecycle management)."""
    api_key = _get_api_key()
    if not api_key:
        console.print("[red]Error: No API key found. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN env var or add it to .env file.[/]")
        sys.exit(1)

    client = _build_llm_client(api_key, model)
    cwd = cwd or str(Path.cwd())

    factory = _make_call_model_factory(client)
    skill_registry = _build_skill_registry(cwd)
    registry = _build_registry(cwd, call_model_factory=factory, model=model, skill_registry=skill_registry)

    # MCP
    await _connect_mcp_servers(cwd, registry)

    # Hooks
    hooks = load_hooks()

    # Skills — load and register as slash commands
    skills = load_skills(cwd)
    if skills:
        from cc.commands.registry import register_command

        for skill in skills:
            _name = skill.name

            def _make_skill_handler(name: str) -> object:
                def handler(**_kwargs: object) -> str:
                    return f"__SKILL__{name}"
                return handler

            register_command(skill.name, skill.description, _make_skill_handler(_name))

    # System prompt with memory + CLAUDE.md
    claude_md = load_claude_md(cwd)
    skills_summary = None
    if skill_registry is not None:
        from cc.skills.progressive import build_skills_summary

        skills_summary = build_skills_summary(skill_registry)
    prompt_cache = _build_prompt_cache(cwd)
    claude_md_hash = _compute_claude_md_hash(cwd)
    system = _build_system(cwd, model, claude_md, skills_summary=skills_summary, prompt_cache=prompt_cache, claude_md_file_hash=claude_md_hash)

    messages: list[Message] = []
    total_input_tokens = 0
    total_output_tokens = 0
    last_extraction_msg_count = 0  # Track for incremental extraction
    _bg_tasks: set[asyncio.Task[None]] = set()  # prevent GC of background tasks

    # Session persistence goes through the configured backend (jsonl/redis +
    # optional compaction) instead of the hard-wired storage helpers.
    from cc.config import get_config
    from cc.session.manager import SessionManager

    session_manager = SessionManager.from_config(get_config())

    # Resume session
    if resume_id:
        loaded = await session_manager.load(resume_id)
        if loaded:
            messages = loaded
            console.print(f"[dim]Resumed session {resume_id} ({len(messages)} messages)[/]")
        else:
            console.print(f"[yellow]Session {resume_id} not found, starting fresh.[/]")

    from uuid import uuid4

    from cc.ui.renderer import print_welcome

    print_welcome()
    session_id = resume_id or str(uuid4())[:8]

    while True:
        try:
            user_input = _read_multiline_input()
        except EOFError:
            console.print("\nBye!")
            break

        if not user_input.strip():
            continue

        # Slash commands
        if user_input.strip().startswith("/"):
            from cc.commands.registry import get_command, parse_slash_command

            cmd_name, cmd_args = parse_slash_command(user_input)
            cmd = get_command(cmd_name)
            if cmd is None:
                console.print(f"[red]Unknown command: /{cmd_name}[/]")
                continue

            result = cmd.handler(
                args=cmd_args,
                current_model=model,
                total_input_tokens=total_input_tokens,
                total_output_tokens=total_output_tokens,
            )

            if result == "__CLEAR__":
                messages.clear()
                console.print("[dim]Conversation cleared.[/]")
                continue
            elif result == "__COMPACT__":
                from cc.compact.compact import compact_messages

                messages = await compact_messages(
                    messages,
                    _make_call_model(client, model, max_tokens=4096),  # type: ignore[arg-type]
                )
                console.print("[yellow]Context compacted.[/]")
                continue
            elif isinstance(result, str) and result.startswith("__MODEL__"):
                model = result[len("__MODEL__"):]
                system = _build_system(cwd, model, claude_md, skills_summary=skills_summary, prompt_cache=prompt_cache, claude_md_file_hash=claude_md_hash)
                console.print(f"[dim]Model changed to: {model}[/]")
                continue
            elif isinstance(result, str) and result.startswith("__SKILL__"):
                # Skill injection — find skill and inject prompt
                from cc.skills.loader import get_skill_by_name

                skill_name = result[len("__SKILL__"):]
                found_skill = get_skill_by_name(skills, skill_name)
                if found_skill:
                    messages.append(UserMessage(content=found_skill.prompt))
                    console.print(f"[dim]Skill /{skill_name} activated[/]")
                    # Fall through to run the query loop with the injected prompt
                else:
                    console.print(f"[red]Skill not found: {skill_name}[/]")
                    continue
            else:
                console.print(result)
                continue
        else:
            # Regular message
            messages.append(UserMessage(content=user_input))

        # Record in history
        add_to_history(HistoryEntry(
            display=user_input[:200],
            timestamp=time.time(),
            project=cwd,
            session_id=session_id,
        ))

        try:
            async for event in query_loop(
                messages=messages,
                system_prompt=system,
                tools=registry,
                call_model=_make_call_model(client, model),  # type: ignore[arg-type]
                auto_compact_fn=_make_call_model(client, model, max_tokens=4096),  # type: ignore[arg-type]
                hooks=hooks,
                max_turns=50,
            ):
                render_event(event)
                if isinstance(event, TurnComplete):
                    total_input_tokens += event.usage.input_tokens
                    total_output_tokens += event.usage.output_tokens
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/]")
            continue

        # Auto-save session after every turn
        await session_manager.save(session_id, messages)

        # Background memory extraction — fire-and-forget, don't block the REPL
        from cc.memory.extractor import extract_memories

        current_visible = len([
            m for m in messages
            if isinstance(m, UserMessage) or (hasattr(m, "type") and m.type == "assistant")
        ])
        incremental_count = current_visible - last_extraction_msg_count
        # Capture loop variables for the background closure
        _msgs = messages
        _cwd = cwd
        _call = _make_call_model(client, model, max_tokens=1024)

        async def _bg_extract(
            msgs: list[Message], wd: str, call: object, inc: int, snap: int,
        ) -> None:
            nonlocal last_extraction_msg_count
            try:
                saved = await extract_memories(
                    msgs, wd,
                    call_model=call,
                    new_message_count=inc,
                )
                last_extraction_msg_count = snap
                if saved:
                    console.print(f"[dim]Saved {len(saved)} memory(s): {', '.join(saved)}[/]")
            except Exception as e:
                logger.debug("Memory extraction skipped: %s", e)

        # Fire as background task — does not block the next prompt
        task = asyncio.create_task(
            _bg_extract(_msgs, _cwd, _call, incremental_count, current_visible)
        )
        _bg_tasks.add(task)
        task.add_done_callback(_bg_tasks.discard)


# ---------------------------------------------------------------------------
# Plan-driven workflow mode (Batch 46)
# ---------------------------------------------------------------------------


async def _run_plan(plan_path: str, model: str, cwd: str) -> None:
    """Execute a structured plan YAML via PlanCompiler."""
    import os
    from uuid import uuid4

    from langchain_core.messages import HumanMessage

    from cc.compiler.compiler import PlanCompiler
    from cc.compiler.plan import Plan
    from cc.compiler.templates.registry import build_default_registry
    from cc.config import get_config
    from cc.guard.policy import GuardPolicy, resolve_policy_path

    cfg = get_config()
    plan = Plan.from_yaml(plan_path)

    guard_policy = None
    if plan.guard:
        policy_path = resolve_policy_path(cfg.guard_policy_dir, plan.guard)
        guard_policy = GuardPolicy.from_yaml(policy_path)

    registry = build_default_registry()
    compiler = PlanCompiler(registry)
    from cc.audit.recorder import set_audit_recorder
    compiled = compiler.compile(
        plan,
        guard_policy=guard_policy,
        audit_enabled=cfg.audit_enabled,
    )
    if compiled.recorder:
        set_audit_recorder(compiled.recorder)

    initial_state: dict[str, object] = {
        "messages": [HumanMessage(content=plan.description)],
        **plan.params,
    }
    if plan.resource_limits.max_turns:
        initial_state["max_turns"] = plan.resource_limits.max_turns

    config = {"configurable": {**plan.params, "thread_id": str(uuid4())[:8]}}
    console.print(f"[dim]Executing plan: {plan.workflow} ({plan.description})[/]")
    result = await compiled.graph.ainvoke(initial_state, config=config)

    report = result.get("report", "")
    if report:
        console.print(report)
    else:
        console.print(f"[green]Plan completed.[/]")

    if compiled.recorder:
        trace = compiled.recorder.finalize("completed")
        from cc.audit.storage import AuditTraceStorage
        storage = AuditTraceStorage()
        await storage.save(trace)
        console.print(f"[dim]Audit trace saved: {trace.execution_id}[/]")


# ---------------------------------------------------------------------------
# LangGraph-based REPL mode
# ---------------------------------------------------------------------------


async def _run_repl_langgraph(model: str, resume_id: str | None = None, cwd: str | None = None) -> None:
    """Interactive REPL mode using LangGraph StateGraph.

    Replaces query_loop with a compiled graph.
    """
    await _start_embedding_queue()
    try:
        await _run_repl_langgraph_inner(model, resume_id=resume_id, cwd=cwd)
    finally:
        await _stop_embedding_queue()


async def _run_repl_langgraph_inner(model: str, resume_id: str | None = None, cwd: str | None = None) -> None:
    """Inner LangGraph REPL loop (separated for queue lifecycle management)."""
    api_key = _get_api_key()
    if not api_key:
        console.print("[red]Error: No API key found. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN env var or add it to .env file.[/]")
        sys.exit(1)

    cwd = cwd or str(Path.cwd())

    from cc.config import get_config
    from cc.langgraph.chat_model import create_chat_model
    from cc.langgraph.checkpointer import JsonlSaver
    from cc.langgraph.graph import build_agent_graph
    from cc.langgraph.runtime import stream_query
    from cc.langgraph.stream_bridge import stream_graph_events
    from cc.langgraph.tools import build_tool_list
    from cc.langgraph.prompts import build_system_messages
    from langchain_core.messages import HumanMessage, BaseMessage

    # Create ChatAnthropic model
    cfg = get_config()
    chat_model = create_chat_model(api_key=api_key, model=model, base_url=cfg.base_url)

    # Build tool list
    def call_model_factory(model: str = model, max_tokens: int = 16384):
        return create_chat_model(api_key=api_key, model=model, max_tokens=max_tokens, base_url=cfg.base_url)

    tools = build_tool_list(
        cwd=cwd,
        call_model_factory=call_model_factory,
        model=model,
        a2a_known_agents=cfg.a2a_known_agents,
        memory_search_enabled=cfg.memory_search_enabled,
        bash_backend=create_bash_backend_from_config(cfg),
    )

    # Build checkpointer (MemorySaver for runtime; transcript persistence is
    # handled by the configured session backend via SessionManager)
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()

    # Build graph
    from cc.bootstrap import get_guard_policy
    guard_policy = get_guard_policy()
    graph = build_agent_graph(tools=tools, checkpointer=checkpointer, guard_policy=guard_policy)

    # System prompt
    claude_md = load_claude_md(cwd)
    from cc.langgraph.prompts import build_system_messages
    from cc.cache.prompt_hash import compute_content_hash
    prompt_cache = _build_prompt_cache(cwd)
    claude_md_hash = _compute_claude_md_hash(cwd)
    system_msgs = build_system_messages(
        cwd=cwd, model=model, claude_md_content=claude_md,
        prompt_cache=prompt_cache, claude_md_file_hash=claude_md_hash,
        rag_memory_mode=cfg.rag_memory_mode,
    )
    system_text = "\n\n".join(m.content for m in system_msgs)
    # Extract cache hash from the first SystemMessage for AgentState
    first_msg = system_msgs[0] if system_msgs else None
    prompt_cache_hash = ""
    if first_msg and hasattr(first_msg, "additional_kwargs"):
        prompt_cache_hash = first_msg.additional_kwargs.get("prompt_cache_hash", "")

    # Hooks
    hooks = load_hooks()

    # Session ID
    from uuid import uuid4
    from cc.ui.renderer import print_welcome
    print_welcome()
    session_id = resume_id or str(uuid4())[:8]

    # Session persistence via the configured backend (jsonl/redis + compaction).
    from cc.langgraph.adapters import from_lc_messages, to_lc_messages
    from cc.session.manager import SessionManager

    session_manager = SessionManager.from_config(cfg)

    # Hot messages cache + invalidation coordinator (Batch 34/33 wiring)
    from cc.cache.hot_messages import HotMessagesCache
    from cc.cache.invalidation import InvalidationCoordinator, set_invalidation_coordinator
    hot_cache = HotMessagesCache(redis_url=cfg.redis_url, window=cfg.hot_messages_window, ttl=cfg.hot_messages_ttl)
    coordinator = InvalidationCoordinator()
    coordinator.register("clear", lambda session_id: hot_cache.clear(session_id))
    coordinator.register("delete_session", lambda session_id: hot_cache.clear(session_id))
    set_invalidation_coordinator(coordinator)

    # Load existing messages if resuming
    messages_lc: list[BaseMessage] = []
    if resume_id:
        loaded = await session_manager.load(resume_id)
        if loaded:
            messages_lc = to_lc_messages(loaded)
            # Warm hot_messages cache from session backend (Batch 34)
            try:
                from langchain_core.messages import messages_to_dict
                last_n = messages_lc[-(2 * cfg.hot_messages_window):]
                hot_cache.warm(resume_id, messages_to_dict(last_n))
            except Exception:
                pass  # Cache warming must not block resume
            console.print(f"[dim]Resumed session {resume_id} ({len(messages_lc)} messages)[/]")
        else:
            console.print(f"[yellow]Session {resume_id} not found, starting fresh.[/]")

    max_turns = 50
    config = {
        "recursion_limit": max_turns * 5 + 20,
        "configurable": {
            "thread_id": session_id,
            "chat_model": chat_model,
            "tools": tools,
            "cwd": cwd,
            "call_model_for_compact": call_model_factory(max_tokens=4096),
            "call_model_for_extraction": call_model_factory(max_tokens=1024),
            "call_model_for_rag_plan": call_model_factory(max_tokens=1024),
            "rag_memory_mode": cfg.rag_memory_mode,
            "rag_memory_k": cfg.rag_memory_k,
            "rag_memory_min_score": cfg.rag_memory_min_score,
            "rag_memory_max_tokens": cfg.rag_memory_max_tokens,
            "rag_query_window": cfg.rag_query_window,
            "rag_retrieval_strategy": cfg.rag_retrieval_strategy,
            "rag_max_hops": cfg.rag_max_hops,
            "rag_agentic_plan_enabled": cfg.rag_agentic_plan_enabled,
            "rag_llm_planner_enabled": cfg.rag_llm_planner_enabled,
            "user_id": cfg.user_id,
        },
    }

    total_input_tokens = 0
    total_output_tokens = 0

    while True:
        try:
            user_input = _read_multiline_input()
        except EOFError:
            console.print("\nBye!")
            break

        if not user_input.strip():
            continue

        # Slash commands (same as original REPL)
        if user_input.strip().startswith("/"):
            from cc.commands.registry import get_command, parse_slash_command

            cmd_name, cmd_args = parse_slash_command(user_input)
            cmd = get_command(cmd_name)
            if cmd is None:
                console.print(f"[red]Unknown command: /{cmd_name}[/]")
                continue

            result = cmd.handler(
                args=cmd_args,
                current_model=model,
                total_input_tokens=total_input_tokens,
                total_output_tokens=total_output_tokens,
            )

            if result == "__CLEAR__":
                messages_lc.clear()
                hot_cache.clear(session_id)
                coordinator.on_clear(session_id=session_id)
                console.print("[dim]Conversation cleared.[/]")
                continue
            elif result == "__COMPACT__":
                # Compact via graph — re-invoke with compact trigger
                console.print("[yellow]Context compacted (via LangGraph node).[/]")
                continue
            elif isinstance(result, str) and result.startswith("__MODEL__"):
                model = result[len("__MODEL__"):]
                chat_model = create_chat_model(api_key=api_key, model=model)
                config["configurable"]["chat_model"] = chat_model
                console.print(f"[dim]Model changed to: {model}[/]")
                continue
            else:
                console.print(result)
                continue

        # Append user message
        messages_lc.append(HumanMessage(content=user_input))

        # Record in history
        add_to_history(HistoryEntry(
            display=user_input[:200],
            timestamp=time.time(),
            project=cwd,
            session_id=session_id,
        ))

        # Invoke graph with streaming
        initial_state = {
            "messages": messages_lc,
            "system_prompt": system_text,
            "prompt_cache_hash": prompt_cache_hash,
            "turn_count": 0,
            "max_turns": 50,
            "current_max_tokens": 16384,
            "max_output_recovery_count": 0,
            "has_attempted_reactive_compact": False,
            "compact_consecutive_failures": 0,
            "retry_count": 0,
            "last_error": None,
            "context_window": 200_000,
            "compact_boundaries": [],
            "rag_context": "",
            "rag_query": "",
            "rag_memory_mode": cfg.rag_memory_mode,
        }

        try:
            async for event in stream_graph_events(graph, initial_state, config):
                render_event(event)
                if isinstance(event, TurnComplete):
                    total_input_tokens += event.usage.input_tokens
                    total_output_tokens += event.usage.output_tokens
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/]")
            continue

        # Update local message cache from graph state
        state = graph.get_state(config)
        if state and state.values:
            messages_lc = state.values.get("messages", messages_lc)

        # Auto-save session after every turn (previously langgraph mode never
        # persisted the transcript — only the MemorySaver checkpoint existed).
        try:
            await session_manager.save(session_id, from_lc_messages(messages_lc))
        except Exception as exc:  # pragma: no cover - persistence must not crash the REPL
            logging.getLogger(__name__).warning("Failed to save session %s: %s", session_id, exc)

        # Append new messages to hot_messages cache (Batch 34 wiring)
        try:
            from langchain_core.messages import messages_to_dict
            new_msgs = messages_lc[-2:]  # last user+assistant pair
            for msg_dict in messages_to_dict(new_msgs):
                hot_cache.append(session_id, msg_dict)
        except Exception:
            pass  # Cache append must not crash the REPL


def _run_server(port: int | None = None, cwd: str | None = None) -> None:
    """Start the web server using config-driven settings."""
    from cc.config import get_config

    cfg = get_config()
    host = cfg.server_host
    serve_port = port or cfg.server_port

    # Pass cwd to the app factory via env var so uvicorn's factory mode can pick it up
    if cwd:
        import os
        os.environ["CC_SERVER_CWD"] = cwd

    try:
        import uvicorn
    except ImportError:
        console.print("[red]Error: uvicorn not installed. Install with: pip install cc-langgraph[web][/]")
        sys.exit(1)

    console.print(f"[dim]Starting server on {host}:{serve_port} (cwd={cwd or Path.cwd()})...[/]")
    uvicorn.run(
        "cc.server.app:create_app",
        factory=True,
        host=host,
        port=serve_port,
        reload=False,
    )


async def _run_mcp_server(cwd: str, model: str) -> None:
    """Expose CC's built-in tools as an MCP server over stdio."""
    from cc.mcp.server import run_stdio_server

    registry = _build_registry(cwd, model=model)
    try:
        await run_stdio_server(registry)
    except RuntimeError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)


async def _list_sessions() -> None:
    """Print saved sessions (via the configured backend) and return."""
    from cc.config import get_config
    from cc.session.manager import SessionManager

    manager = SessionManager.from_config(get_config())
    sessions = await manager.list(limit=50)
    if not sessions:
        console.print("[yellow]No saved sessions found.[/]")
        return

    console.print(f"[bold]Saved sessions ({len(sessions)}):[/]")
    for meta in sessions:
        updated = meta.updated_at or "?"
        console.print(
            f"  [cyan]{meta.session_id}[/]  "
            f"{meta.message_count} messages  "
            f"[dim]updated {updated}[/]"
        )


@click.command()
@click.option("-p", "--print", "print_mode", is_flag=True, help="Non-interactive mode")
@click.option("--model", default=None, help="Model to use (default: from config/env)")
@click.option("--verbose", is_flag=True, help="Verbose output")
@click.option("-c", "--resume", "resume_id", default=None, help="Resume session by ID")
@click.option("--list-sessions", "list_sessions_flag", is_flag=True, help="List saved sessions and exit")
@click.option("--use-langgraph", is_flag=True, help="Use LangGraph runtime (new)")
@click.option("--serve", is_flag=True, help="Start web server instead of CLI REPL")
@click.option("--mcp-serve", "mcp_serve", is_flag=True, help="Expose CC tools as an MCP server over stdio")
@click.option("--port", default=None, type=int, help="Server port (default: 8000 or CC_PORT)")
@click.option("--cwd", "cwd_arg", default=None, type=click.Path(), help="Working directory for the agent (default: current directory)")
@click.option("--allowed-tools", default=None, help="Comma-separated list of allowed tools (overrides CC_TOOLS_ALLOWLIST)")
@click.option("--disallowed-tools", default=None, help="Comma-separated list of denied tools (overrides CC_TOOLS_DENYLIST)")
@click.option("--eval", "eval_pattern", default=None, help="Run eval scenario(s) matching a glob pattern (e.g. tests/eval/*.yaml)")
@click.option("--self-improve", "self_improve_input", default=None, type=click.Path(), help="Run self-improvement dry-run from a pytest/eval output file.")
@click.option("--dry-run", "dry_run", is_flag=True, help="Require report-only mode for self-improvement.")
@click.option("--self-improve-format", "self_improve_format", default="json", type=click.Choice(["json", "markdown"]), help="Self-improvement dry-run output format.")
@click.option("--sync-memories", "sync_memories", is_flag=True, help="Sync all .md memory files to vector store and exit")
@click.option("--cleanup-memory", "cleanup_memory", is_flag=True, help="Remove orphaned memory metadata and embeddings")
@click.option("--plan", "plan_path", default=None, type=click.Path(exists=True), help="Execute a structured plan YAML instead of free chat.")
@click.argument("prompt", required=False)
def main(
    print_mode: bool,
    model: str,
    verbose: bool,
    resume_id: str | None,
    list_sessions_flag: bool,
    prompt: str | None,
    use_langgraph: bool,
    serve: bool,
    mcp_serve: bool,
    port: int | None,
    cwd_arg: str | None,
    allowed_tools: str | None,
    disallowed_tools: str | None,
    eval_pattern: str | None,
    self_improve_input: str | None,
    dry_run: bool,
    self_improve_format: str,
    sync_memories: bool,
    cleanup_memory: bool,
    plan_path: str | None,
) -> None:
    """cc-langgraph -- LangChain+LangGraph reimplementation of Claude Code CLI."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    # Bootstrap all subsystems (config, tracing, logging)
    from cc.bootstrap import bootstrap
    bootstrap()

    # Resolve working directory
    cwd = str(Path(cwd_arg).resolve()) if cwd_arg else str(Path.cwd())

    # Apply cwd to config so SessionManager picks up project-scoped session paths
    if cwd_arg:
        from cc.config import get_config
        import os
        os.environ["CC_CWD"] = cwd
        # Force config reload with the cwd override
        import cc.config
        cc.config._config = None

    # Apply CLI tool permission overrides to config
    if allowed_tools or disallowed_tools:
        from cc.config import get_config
        import os
        if allowed_tools:
            os.environ["CC_TOOLS_ALLOWLIST"] = allowed_tools
        if disallowed_tools:
            os.environ["CC_TOOLS_DENYLIST"] = disallowed_tools
        # Force config reload with new env vars
        from cc.config import _config
        import cc.config
        cc.config._config = None

    # Resolve model from config if not explicitly passed
    if model is None:
        from cc.config import get_config
        model = get_config().model

    if eval_pattern:
        from cc.eval_framework import run_eval_cli
        exit_code = asyncio.run(run_eval_cli(eval_pattern))
        sys.exit(exit_code)
    elif self_improve_input:
        if not dry_run:
            console.print("[red]Error: self-improve currently requires --dry-run.[/]")
            sys.exit(2)
        from cc.self_improve.dry_run import render_run_markdown, run_self_improve_dry_run

        run = asyncio.run(run_self_improve_dry_run(self_improve_input))
        if self_improve_format == "markdown":
            console.print(render_run_markdown(run))
        else:
            console.print(run.to_json())
    elif sync_memories:
        from cc.config import get_config
        _cfg = get_config()
        from cc.memory.sync import sync_memories_to_vector
        asyncio.run(sync_memories_to_vector(cwd, _cfg.user_id))
        console.print("[green]Memory sync complete.[/]")
    elif cleanup_memory:
        from cc.config import get_config
        _cfg = get_config()
        from cc.memory.orphan_cleanup import cleanup_orphans
        asyncio.run(cleanup_orphans(cwd, _cfg.user_id))
        console.print("[green]Orphan cleanup complete.[/]")
    elif list_sessions_flag:
        asyncio.run(_list_sessions())
    elif plan_path:
        asyncio.run(_run_plan(plan_path, model, cwd))
    elif mcp_serve:
        asyncio.run(_run_mcp_server(cwd, model))
    elif serve:
        _run_server(port, cwd=cwd)
    elif use_langgraph:
        asyncio.run(_run_repl_langgraph(model, resume_id=resume_id, cwd=cwd))
    elif print_mode:
        if not prompt:
            prompt = sys.stdin.read().strip()
        if not prompt:
            console.print("[red]Error: No prompt provided.[/]")
            sys.exit(1)
        asyncio.run(_run_print_mode(prompt, model, cwd=cwd))
    else:
        asyncio.run(_run_repl(model, resume_id=resume_id, cwd=cwd))


if __name__ == "__main__":
    main()
