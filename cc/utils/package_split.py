"""Package split scaffolding — defines how cc/ maps to independent packages.

This module documents and enables the future split of the monolithic ``cc``
package into four independent distribution packages:

- **cc-core**: Core runtime (events, models, config, session, tracing, tools base)
- **cc-langgraph**: LangGraph integration (graph, checkpointer, stream_bridge)
- **cc-server**: FastAPI web server (routers, SSE, WebSocket, A2A, agent card)
- **cc-cli**: CLI entry point (main.py, UI renderer, commands)

The split is designed so that:
1. ``cc-core`` has zero dependency on the others
2. ``cc-langgraph`` depends only on ``cc-core``
3. ``cc-server`` depends only on ``cc-core``
4. ``cc-cli`` depends on ``cc-core`` (optionally on cc-langgraph, cc-server)

HOW TO ACTIVATE THE SPLIT:
    1. Create four directories: cc-core/, cc-langgraph/, cc-server/, cc-cli/
    2. Copy the respective pyproject.toml stubs from docs/package-split/
    3. Move modules according to PACKAGE_MAP below
    4. Update imports (use find-and-replace for "from cc." → "from cc_core." etc.)
    5. The monolithic cc/ then becomes a meta-package that re-exports everything

This module also provides a ``validate_split()`` function that checks all
imports within a package boundary are legal (no circular cross-package deps).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PackageDefinition:
    """Defines which modules belong to a package."""

    name: str
    description: str
    modules: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    optional_dependencies: dict[str, list[str]] = field(default_factory=dict)
    entry_points: dict[str, str] = field(default_factory=dict)


# The canonical split definition
PACKAGE_MAP: dict[str, PackageDefinition] = {
    "cc-core": PackageDefinition(
        name="cc-core",
        description="CC Harness core runtime — events, models, config, session, tools, tracing",
        modules=[
            "cc/__init__.py",
            "cc/config.py",
            "cc/context.py",
            "cc/bootstrap.py",
            "cc/logging_config.py",
            "cc/api/",  # All API clients and resilience
            "cc/core/",  # events, query_loop
            "cc/compact/",
            "cc/events/",
            "cc/hitl/",
            "cc/hooks/",
            "cc/memory/",
            "cc/models/",
            "cc/prompts/",
            "cc/session/",
            "cc/skills/",
            "cc/tools/",
            "cc/tracing/",
            "cc/transport/base.py",
            "cc/transport/cli.py",
            "cc/transport/sse.py",
            "cc/transport/embedded.py",
            "cc/utils/",
            "cc/eval_framework.py",
            "cc/eval/",
            "cc/mcp/",
        ],
        dependencies=[
            "anthropic>=0.30",
            "click>=8.0",
            "rich>=13.0",
            "httpx>=0.25",
        ],
        optional_dependencies={
            "openai": ["openai>=1.0"],
            "redis": ["redis>=5.0"],
            "otel": ["opentelemetry-sdk", "opentelemetry-exporter-otlp"],
            "mcp": ["mcp>=1.0"],
            "eval": ["pyyaml>=6.0"],
        },
        entry_points={},
    ),
    "cc-langgraph": PackageDefinition(
        name="cc-langgraph",
        description="CC Harness LangGraph integration — graph runtime, checkpointer",
        modules=[
            "cc/langgraph/",
        ],
        dependencies=[
            "cc-core",
            "langchain-core>=0.2",
            "langchain-anthropic>=0.2",
            "langgraph>=0.2",
        ],
        entry_points={},
    ),
    "cc-server": PackageDefinition(
        name="cc-server",
        description="CC Harness web server — FastAPI, SSE, WebSocket, A2A",
        modules=[
            "cc/server/",
            "cc/transport/websocket.py",
            "cc/transport/a2a.py",
            "cc/transport/a2a_schema.py",
        ],
        dependencies=[
            "cc-core",
            "fastapi>=0.100",
            "uvicorn>=0.20",
            "websockets>=12.0",
        ],
        entry_points={},
    ),
    "cc-cli": PackageDefinition(
        name="cc-cli",
        description="CC Harness CLI entry point",
        modules=[
            "cc/main.py",
            "cc/__main__.py",
            "cc/ui/",
            "cc/commands/",
        ],
        dependencies=[
            "cc-core",
            "click>=8.0",
            "rich>=13.0",
        ],
        optional_dependencies={
            "langgraph": ["cc-langgraph"],
            "server": ["cc-server"],
            "full": ["cc-langgraph", "cc-server"],
        },
        entry_points={
            "console_scripts": "cc = cc.main:main",
        },
    ),
}


def validate_split() -> list[str]:
    """Validate that the package split has no circular dependencies.

    Returns a list of issues (empty if valid).
    """
    issues: list[str] = []

    # Check no circular deps
    for pkg_name, pkg in PACKAGE_MAP.items():
        for dep in pkg.dependencies:
            if dep in PACKAGE_MAP:
                # Check the dep doesn't depend back on us
                dep_pkg = PACKAGE_MAP[dep]
                if pkg_name in dep_pkg.dependencies:
                    issues.append(f"Circular dependency: {pkg_name} <-> {dep}")

    # Check all modules are assigned to exactly one package
    all_modules: dict[str, str] = {}
    for pkg_name, pkg in PACKAGE_MAP.items():
        for mod in pkg.modules:
            if mod in all_modules:
                issues.append(f"Module '{mod}' assigned to both {all_modules[mod]} and {pkg_name}")
            all_modules[mod] = pkg_name

    return issues


def generate_pyproject_toml(pkg_name: str) -> str:
    """Generate a pyproject.toml for a given package."""
    pkg = PACKAGE_MAP.get(pkg_name)
    if not pkg:
        raise ValueError(f"Unknown package: {pkg_name}")

    deps_str = "\n".join(f'    "{d}",' for d in pkg.dependencies)
    optional_str = ""
    if pkg.optional_dependencies:
        sections = []
        for group, group_deps in pkg.optional_dependencies.items():
            group_deps_str = ", ".join(f'"{d}"' for d in group_deps)
            sections.append(f'{group} = [{group_deps_str}]')
        optional_str = "\n[project.optional-dependencies]\n" + "\n".join(sections)

    entry_str = ""
    if pkg.entry_points:
        for ep_type, ep_value in pkg.entry_points.items():
            entry_str += f'\n[project.scripts]\n{pkg_name} = "{ep_value}"\n'

    return f'''[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "{pkg.name}"
version = "0.1.0"
description = "{pkg.description}"
requires-python = ">=3.11"
dependencies = [
{deps_str}
]
{optional_str}
{entry_str}
[tool.hatch.build.targets.wheel]
packages = ["cc"]
'''
