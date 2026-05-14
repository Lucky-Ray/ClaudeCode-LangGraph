# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A reimplementation of the Claude Code CLI agent runtime using LangChain + LangGraph. The project has **two runtime modes** sharing the same tool set, prompt system, and domain logic: the original `query_loop` (manual while-loop state machine) and the LangGraph StateGraph runtime (enabled via `--use-langgraph`). The core principle is "framework-driven without regression" — LangChain/LangGraph replaces low-level plumbing, while all domain-specific business logic is preserved.

## Common Commands

```bash
# Install
uv sync                          # Python core deps
uv sync --extra web              # Include FastAPI server deps
cd web && npm install            # Frontend deps

# Run
uv run python -m cc                          # CLI REPL (original query_loop)
uv run python -m cc --use-langgraph          # CLI REPL (LangGraph runtime)
echo "prompt" | uv run python -m cc -p       # Single-shot / pipe mode

# Web dev (two terminals)
make dev-server                  # Terminal 1: FastAPI on :8000
make dev-frontend                # Terminal 2: Vite on :5173 (proxies /api -> :8000)

# Test
make test                        # All tests
make test-unit                   # Unit only
make test-integration            # Integration only
make test-e2e                    # E2E (requires ANTHROPIC_API_KEY, marked @pytest.mark.e2e)
pytest tests/unit/tools/test_bash.py  # Single test file

# Lint / Format / Type check
make lint                        # ruff check
make format                      # ruff format
make typecheck                   # mypy (strict mode)
make check                       # lint + typecheck + test-unit
```

## Architecture

### Dual Runtime Modes

```
cc/main.py
  ├─ _run_repl()         → cc/core/query_loop.py   (original while-loop, direct Anthropic API)
  └─ _run_repl_langgraph() → cc/langgraph/           (StateGraph, ChatAnthropic)
```

Both modes emit `QueryEvent` instances consumed by `cc/ui/renderer.py`, so the terminal UI is mode-agnostic.

### LangGraph StateGraph Flow

```
START → compact_check → (conditional)
          ├─ compact → agent
          └─ agent → (conditional)
               ├─ tools → memory_extract → compact_check
               ├─ error_recovery → (conditional: agent | compact | END)
               └─ END
```

Key nodes: `compact_check` (token estimation), `compact` (context compression), `agent` (ChatAnthropic + bound tools), `error_recovery` (413→compact, 429/529→backoff, max_output→escalate), `tools` (CCToolNode with concurrency batching), `memory_extract` (fire-and-forget).

### Key Architectural Patterns

- **Dual message system**: Internal messages (`UserMessage`, `AssistantMessage`, `CompactBoundaryMessage` in `cc/models/messages.py`) ↔ LangChain messages (`HumanMessage`, `AIMessage`, `ToolMessage`) via `cc/langgraph/adapters.py`. `CompactBoundaryMessage` maps to a State field rather than a message type.
- **Custom message_reducer**: The `messages` field in `AgentState` uses a custom reducer (not LangChain's `add_messages`) to handle removals, updates, and consecutive same-role merging.
- **Event bridge**: `cc/langgraph/stream_bridge.py` maps LangGraph `astream_events()` → `QueryEvent`, keeping the UI layer runtime-agnostic.
- **CCToolNode**: Custom tool node that partitions tool calls by `is_concurrency_safe()`, executes safe ones concurrently, runs PreToolUse/PostToolUse hooks around each tool.

### State Schema (`AgentState` in `cc/langgraph/state.py`)

`messages` (custom reducer), `system_prompt`, `turn_count`, `max_turns`, `current_max_tokens`, `max_output_recovery_count`, `has_attempted_reactive_compact`, `compact_consecutive_failures`, `retry_count`, `last_error`, `context_window`, `compact_boundaries`

### Web Architecture

```
React (web/src) ←SSE/REST→ FastAPI (cc/server/) → LangGraph → Claude API
```

FastAPI server bridges SSE to the React frontend. Main endpoints: `POST /api/query/stream`, `POST /api/query/resume`, `GET /api/query/status/{id}`. Sessions stored as JSONL (shared with CLI).

### Source Layout

- `cc/langgraph/tools/` — CCBaseTool implementations (Bash, FileRead, FileEdit, FileWrite, Glob, Grep, WebFetch, Tasks, AskUser, Agent)
- `cc/tools/` — Original tool implementations (preserved for non-LangGraph mode)
- `cc/prompts/` — System prompt assembly (builder.py assembles 11 sections; claudemd.py loads CLAUDE.md hierarchy with @include)
- `cc/compact/` — Context compression logic
- `cc/memory/` — Background memory extraction
- `cc/hooks/` — PreToolUse/PostToolUse hooks
- `cc/server/` — FastAPI app, routers, SSE bridge, session manager

## Configuration

- **API key**: `ANTHROPIC_API_KEY` env var or `.env` file
- **pyproject.toml**: Entry point `cc = "cc.main:main"`, pytest asyncio_mode=auto, ruff line-length=120, mypy strict
- **Web frontend**: React 18 + Zustand 5 + Vite 6 + Tailwind 3 + TypeScript 5.7

## Documentation

- `docs/00_架构映射.md` — Component mapping (original → LangGraph), StateGraph design
- `docs/10_最终报告_ClaudeCode-LangGraph改造总结.md` — Comprehensive final report with trade-off analysis
- `docs/api/` — REST endpoints, SSE event types, human-in-the-loop flow
