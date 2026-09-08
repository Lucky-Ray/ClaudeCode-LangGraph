"""Batch refactor workflow template — deterministic 5-node graph."""

from __future__ import annotations

import asyncio
import re
import subprocess
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from cc.audit.integration import with_audit
from cc.compiler.plan import PlanResourceLimits


class BatchRefactorState(TypedDict, total=False):
    """State for batch refactor workflow."""

    targets: list[str]
    results: list[dict[str, Any]]
    test_passed: bool
    test_output: str
    report: str
    retry_count: int
    find_pattern: str
    replacement: str
    test_command: str
    scope: str
    max_parallel: int


def _parse_grep_files(output: str) -> list[str]:
    """Extract unique file paths from grep output."""
    files: list[str] = []
    for line in output.splitlines():
        line = line.strip()
        if line and not line.startswith("Error"):
            files.append(line.split(":")[0] if ":" in line else line)
    return list(dict.fromkeys(files))


def _apply_replacement(old_text: str, pattern: str, replacement: str) -> tuple[str, str] | None:
    """Return exact (old_string, new_string) pair for a single FileEdit replacement."""
    try:
        match = re.search(pattern, old_text)
    except re.error:
        match = None
    if match:
        return match.group(0), replacement
    if pattern in old_text:
        return pattern, replacement
    return None


async def find_targets_node(state: BatchRefactorState, config: RunnableConfig) -> dict[str, Any]:
    """Search for target files using Grep tool."""
    from cc.langgraph.tools.grep import GrepTool

    cfg = config.get("configurable", {})
    pattern = state.get("find_pattern") or cfg.get("find_pattern", "")
    scope = state.get("scope") or cfg.get("scope", ".")
    grep = GrepTool()
    result = await grep.ainvoke({"pattern": pattern, "path": scope, "output_mode": "files_with_matches"})
    targets = _parse_grep_files(str(result))
    return {"targets": targets}


async def replace_file_node(state: BatchRefactorState, config: RunnableConfig) -> dict[str, Any]:
    """Replace pattern in each target file concurrently via exact FileEdit."""
    from cc.langgraph.tools.file_read import FileReadTool
    from cc.langgraph.tools.file_edit import FileEditTool

    cfg = config.get("configurable", {})
    pattern = state.get("find_pattern") or cfg.get("find_pattern", "")
    replacement = state.get("replacement") or cfg.get("replacement", "")
    max_parallel = state.get("max_parallel") or cfg.get("max_parallel", 5)
    targets = state.get("targets", [])
    results: list[dict[str, Any]] = []

    read_tool = FileReadTool()
    edit_tool = FileEditTool()
    sem = asyncio.Semaphore(max_parallel)

    async def _replace_one(target: str) -> dict[str, Any]:
        async with sem:
            try:
                content = await read_tool.ainvoke({"file_path": target})
                old_text = str(content)
                span = _apply_replacement(old_text, pattern, replacement)
                if span is None:
                    return {"file": target, "success": False, "error": "pattern not found"}
                old_string, new_string = span
                await edit_tool.ainvoke({
                    "file_path": target,
                    "old_string": old_string,
                    "new_string": new_string,
                })
                return {"file": target, "old": old_string, "new": new_string, "success": True}
            except Exception as e:
                return {"file": target, "success": False, "error": str(e)}

    if targets:
        batch_results = await asyncio.gather(*[_replace_one(t) for t in targets])
        results = list(batch_results)
    return {"results": results}


async def verify_changes_node(state: BatchRefactorState, config: RunnableConfig) -> dict[str, Any]:
    """Run test command to verify changes."""
    cfg = config.get("configurable", {})
    test_command = state.get("test_command") or cfg.get("test_command", "")
    if not test_command:
        return {"test_passed": True, "test_output": "no test command configured"}
    try:
        proc = subprocess.run(
            test_command, shell=True, capture_output=True, text=True, timeout=120,
        )
        output = proc.stdout + proc.stderr
        return {"test_passed": proc.returncode == 0, "test_output": output[:2000]}
    except Exception as e:
        return {"test_passed": False, "test_output": str(e)}


async def fix_failures_node(state: BatchRefactorState, config: RunnableConfig) -> dict[str, Any]:
    """Increment retry count on test failure."""
    retry = state.get("retry_count", 0) + 1
    return {"retry_count": retry}


async def generate_report_node(state: BatchRefactorState, config: RunnableConfig) -> dict[str, Any]:
    """Generate summary report."""
    results = state.get("results", [])
    success_count = sum(1 for r in results if r.get("success"))
    report = (
        f"# Batch Refactor Report\n\n"
        f"- Targets: {len(state.get('targets', []))}\n"
        f"- Successful: {success_count}/{len(results)}\n"
        f"- Test passed: {state.get('test_passed', False)}\n"
        f"- Retries: {state.get('retry_count', 0)}\n"
    )
    if state.get("test_output"):
        report += f"\n## Test Output\n```\n{state.get('test_output', '')[:500]}\n```\n"
    return {"report": report}


def _route_after_verify(state: BatchRefactorState) -> str:
    if state.get("test_passed"):
        return "generate_report"
    if state.get("retry_count", 0) >= 3:
        return "generate_report"
    return "fix_failures"


class BatchRefactorTemplate:
    """5-node batch refactor workflow."""

    name = "batch_refactor"
    description = "批量重构：搜索 → 替换 → 验证 → 修复 → 报告"

    def instantiate(self, params: dict[str, Any], limits: PlanResourceLimits) -> Any:
        """Build batch refactor StateGraph."""
        graph = StateGraph(BatchRefactorState)
        graph.add_node("find_targets", with_audit("find_targets", find_targets_node))
        graph.add_node("replace_file", with_audit("replace_file", replace_file_node))
        graph.add_node("verify_changes", with_audit("verify_changes", verify_changes_node))
        graph.add_node("fix_failures", with_audit("fix_failures", fix_failures_node))
        graph.add_node("generate_report", with_audit("generate_report", generate_report_node))

        graph.add_edge(START, "find_targets")
        graph.add_edge("find_targets", "replace_file")
        graph.add_edge("replace_file", "verify_changes")
        graph.add_conditional_edges("verify_changes", _route_after_verify)
        graph.add_edge("fix_failures", "verify_changes")
        graph.add_edge("generate_report", END)
        return graph
