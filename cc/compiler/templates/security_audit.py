"""Security audit workflow template — read-only graph using tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from cc.audit.integration import with_audit
from cc.compiler.plan import PlanResourceLimits

_UNSAFE_DEPS = ("lodash", "minimist", "axios", "node-fetch", "request")


class SecurityAuditState(TypedDict, total=False):
    """State for security audit workflow."""

    files: list[str]
    dependency_findings: list[dict[str, Any]]
    pattern_findings: list[dict[str, Any]]
    aggregated: list[dict[str, Any]]
    report: str
    scan_patterns: list[str]
    dependency_check: bool
    output_report: str


def _parse_grep_files(output: str) -> list[str]:
    """Extract unique file paths from grep output."""
    files: list[str] = []
    for line in output.splitlines():
        line = line.strip()
        if line and not line.startswith("Error"):
            files.append(line.split(":")[0] if ":" in line else line)
    return list(dict.fromkeys(files))


async def scan_codebase_node(state: SecurityAuditState, config: RunnableConfig) -> dict[str, Any]:
    """Collect source files from project directory via Glob tool."""
    from cc.langgraph.tools.glob import GlobTool

    cfg = config.get("configurable", {})
    scope = cfg.get("scope", ".")
    glob_tool = GlobTool()
    result = await glob_tool.ainvoke({
        "pattern": "**/*.{py,js,ts,json,yml,yaml}",
        "path": scope,
    })
    files = _parse_grep_files(str(result))
    if not files:
        root = Path(scope)
        if root.is_dir():
            files = [
                str(p) for p in root.rglob("*")
                if p.is_file() and p.suffix in (".py", ".js", ".ts", ".json", ".yml", ".yaml")
            ]
    return {"files": files}


async def check_dependencies_node(state: SecurityAuditState, config: RunnableConfig) -> dict[str, Any]:
    """Scan dependency files for known unsafe packages via FileRead tool."""
    from cc.langgraph.tools.file_read import FileReadTool

    cfg = config.get("configurable", {})
    if not cfg.get("dependency_check", True):
        return {"dependency_findings": []}
    read_tool = FileReadTool()
    findings: list[dict[str, Any]] = []
    scope = Path(cfg.get("scope", "."))
    dep_files = ["package.json", "requirements.txt", "pyproject.toml"]
    for fname in dep_files:
        fpath = scope / fname
        if not fpath.is_file():
            continue
        content = str(await read_tool.ainvoke({"file_path": str(fpath)}))
        for dep in _UNSAFE_DEPS:
            if dep in content.lower():
                findings.append({"file": str(fpath), "dependency": dep, "severity": "medium"})
    return {"dependency_findings": findings}


async def check_patterns_node(state: SecurityAuditState, config: RunnableConfig) -> dict[str, Any]:
    """Scan source for credential patterns via Grep tool (respects scope, no file cap)."""
    from cc.langgraph.tools.grep import GrepTool

    cfg = config.get("configurable", {})
    patterns = state.get("scan_patterns") or cfg.get("scan_patterns", [])
    scope = cfg.get("scope", ".")
    grep = GrepTool()
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for pat in patterns:
        result = await grep.ainvoke({
            "pattern": pat,
            "path": scope,
            "output_mode": "files_with_matches",
        })
        for fpath in _parse_grep_files(str(result)):
            key = (fpath, pat)
            if key not in seen:
                seen.add(key)
                findings.append({"file": fpath, "pattern": pat, "severity": "high"})
    return {"pattern_findings": findings}


async def aggregate_findings_node(state: SecurityAuditState, config: RunnableConfig) -> dict[str, Any]:
    """Merge dependency and pattern scan results."""
    aggregated = state.get("dependency_findings", []) + state.get("pattern_findings", [])
    return {"aggregated": aggregated}


async def generate_report_node(state: SecurityAuditState, config: RunnableConfig) -> dict[str, Any]:
    """Generate markdown security audit report."""
    cfg = config.get("configurable", {})
    findings = state.get("aggregated", [])
    high = [f for f in findings if f.get("severity") == "high"]
    medium = [f for f in findings if f.get("severity") == "medium"]
    report = (
        f"# Security Audit Report\n\n"
        f"- Files scanned: {len(state.get('files', []))}\n"
        f"- Total findings: {len(findings)}\n"
        f"- High severity: {len(high)}\n"
        f"- Medium severity: {len(medium)}\n\n"
    )
    if high:
        report += "## Critical Findings\n"
        for f in high:
            report += f"- `{f.get('file')}`: pattern `{f.get('pattern')}`\n"
    if medium:
        report += "\n## Dependency Warnings\n"
        for f in medium:
            report += f"- `{f.get('file')}`: dependency `{f.get('dependency')}`\n"
    if not findings:
        report += "\nNo security issues detected.\n"
    output_path = cfg.get("output_report", "security_audit_report.md")
    return {"report": report, "output_report": output_path}


class SecurityAuditTemplate:
    """Read-only security audit workflow."""

    name = "security_audit"
    description = "安全审计：扫描代码库 + 依赖 + 凭证模式"

    def instantiate(self, params: dict[str, Any], limits: PlanResourceLimits) -> Any:
        """Build security audit StateGraph."""
        graph = StateGraph(SecurityAuditState)
        graph.add_node("scan_codebase", with_audit("scan_codebase", scan_codebase_node))
        graph.add_node("check_dependencies", with_audit("check_dependencies", check_dependencies_node))
        graph.add_node("check_patterns", with_audit("check_patterns", check_patterns_node))
        graph.add_node("aggregate_findings", with_audit("aggregate_findings", aggregate_findings_node))
        graph.add_node("generate_report", with_audit("generate_report", generate_report_node))

        graph.add_edge(START, "scan_codebase")
        graph.add_edge("scan_codebase", "check_dependencies")
        graph.add_edge("check_dependencies", "check_patterns")
        graph.add_edge("check_patterns", "aggregate_findings")
        graph.add_edge("aggregate_findings", "generate_report")
        graph.add_edge("generate_report", END)
        return graph
