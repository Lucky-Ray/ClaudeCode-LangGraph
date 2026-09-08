"""Eval Framework — repeatable agent behavior testing.

Provides YAML-driven scenario testing for the CC agent: mock tools, scripted
LLM responses, and assertion-based verification of agent behavior.

This module combines schema, mocks, assertions, and runner in one file to avoid
needing a new package directory. Once the ``cc/eval/`` package dir is created,
these can be split into separate files.

Usage:
    from cc.eval_framework import EvalRunner, EvalScenario

    scenario = EvalScenario.from_yaml("tests/eval/file_read.yaml")
    runner = EvalRunner()
    result = await runner.run(scenario)
    assert result.passed
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ============================================================================
# Schema — EvalScenario + supporting types
# ============================================================================


@dataclass
class Turn:
    """A single conversation turn in an eval scenario."""

    role: str  # "user" | "assistant"
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolMockSpec:
    """Specification for mocking a tool's behavior."""

    returns: str | None = None  # Fixed return content
    raises: str | None = None  # Simulate error
    call_through: bool = False  # Use real execution

    @classmethod
    def from_dict(cls, data: dict[str, Any] | str) -> ToolMockSpec:
        if isinstance(data, str):
            return cls(returns=data)
        return cls(
            returns=data.get("returns"),
            raises=data.get("raises"),
            call_through=data.get("call_through", False),
        )


@dataclass
class Assertion:
    """A single assertion to verify after scenario execution."""

    type: str  # tool_called, tool_not_called, output_contains, tool_input_matches, turn_count_lte
    args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Assertion:
        atype = data.get("type", "")
        args = {k: v for k, v in data.items() if k != "type"}
        return cls(type=atype, args=args)


@dataclass
class ScriptedResponse:
    """A scripted LLM response for one turn."""

    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    thinking: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | str) -> ScriptedResponse:
        if isinstance(data, str):
            return cls(content=data)
        return cls(
            content=data.get("content", ""),
            tool_calls=data.get("tool_calls", []),
            thinking=data.get("thinking"),
        )


@dataclass
class EvalScenario:
    """Complete eval scenario definition."""

    id: str
    description: str = ""
    turns: list[Turn] = field(default_factory=list)
    tool_mocks: dict[str, ToolMockSpec] = field(default_factory=dict)
    scripted_responses: list[ScriptedResponse] = field(default_factory=list)
    assertions: list[Assertion] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalScenario:
        """Create from a plain dict (useful for inline test definitions)."""
        turns = [
            Turn(
                role=t.get("role", "user"),
                content=t.get("content", ""),
                tool_calls=t.get("tool_calls", []),
            )
            for t in data.get("turns", [])
        ]
        tool_mocks = {
            name: ToolMockSpec.from_dict(spec)
            for name, spec in data.get("tool_mocks", {}).items()
        }
        scripted_responses = [
            ScriptedResponse.from_dict(r)
            for r in data.get("scripted_responses", [])
        ]
        assertions = [
            Assertion.from_dict(a)
            for a in data.get("assertions", [])
        ]
        return cls(
            id=data.get("id", "unnamed"),
            description=data.get("description", ""),
            turns=turns,
            tool_mocks=tool_mocks,
            scripted_responses=scripted_responses,
            assertions=assertions,
        )

    @classmethod
    def from_yaml(cls, path: str) -> EvalScenario:
        """Load scenario from a YAML file.

        Requires PyYAML (optional dependency).
        """
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "Eval framework requires PyYAML. Install with: pip install pyyaml"
            ) from exc

        from pathlib import Path

        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        return cls.from_dict(data)


# ============================================================================
# Mock Tools — MockToolRegistry
# ============================================================================


@dataclass
class MockToolResult:
    """Result from a mock tool execution."""

    content: str
    is_error: bool = False


class MockToolRegistry:
    """Wraps tool execution with mock specifications.

    For tools listed in ``tool_mocks``:
    - ``returns``: Return fixed content
    - ``raises``: Return error result
    - ``call_through``: Execute the real tool (not supported in eval — raises)

    Tools not in the mock spec are denied with an error message.
    """

    def __init__(self, tool_mocks: dict[str, ToolMockSpec]) -> None:
        self._mocks = tool_mocks
        self._call_log: list[dict[str, Any]] = []

    @property
    def call_log(self) -> list[dict[str, Any]]:
        """All tool calls recorded during execution."""
        return self._call_log

    async def execute(self, tool_name: str, tool_input: dict[str, Any]) -> MockToolResult:
        """Execute a mock tool call."""
        self._call_log.append({"name": tool_name, "input": tool_input})

        spec = self._mocks.get(tool_name)
        if spec is None:
            return MockToolResult(
                content=f"Tool '{tool_name}' not mocked in this eval scenario",
                is_error=True,
            )

        if spec.raises:
            return MockToolResult(content=spec.raises, is_error=True)

        if spec.call_through:
            return MockToolResult(
                content="call_through not supported in eval mode",
                is_error=True,
            )

        return MockToolResult(content=spec.returns or "")


# ============================================================================
# Mock LLM — ScriptedLLMClient
# ============================================================================


class ScriptedLLMClient:
    """Yields pre-scripted responses as QueryEvent streams.

    Each call to ``stream()`` consumes the next scripted response from the list.
    When the list is exhausted, yields a simple text completion.
    """

    def __init__(self, responses: list[ScriptedResponse]) -> None:
        self._responses = list(responses)
        self._index = 0

    async def stream(self, **kwargs: Any) -> Any:
        """Async generator yielding QueryEvent objects for the next scripted response."""
        from cc.core.events import TextDelta, ToolUseStart, TurnComplete
        from cc.models.content_blocks import TextBlock, ToolUseBlock
        from cc.models.messages import Usage

        if self._index < len(self._responses):
            response = self._responses[self._index]
            self._index += 1
        else:
            # Exhausted — return a simple completion
            response = ScriptedResponse(content="[eval: no more scripted responses]")

        blocks: list[Any] = []

        # Emit thinking if present
        if response.thinking:
            from cc.core.events import ThinkingDelta
            yield ThinkingDelta(text=response.thinking)

        # Emit text content
        if response.content:
            yield TextDelta(text=response.content)
            blocks.append(TextBlock(text=response.content))

        # Emit tool calls
        for tc in response.tool_calls:
            tool_name = tc.get("name", "unknown")
            tool_id = tc.get("id", f"eval_{tool_name}_{self._index}")
            tool_input = tc.get("input", {})
            yield ToolUseStart(tool_name=tool_name, tool_id=tool_id, input=tool_input)
            blocks.append(ToolUseBlock(id=tool_id, name=tool_name, input=tool_input))

        # TurnComplete
        yield TurnComplete(
            stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=50),
        )


# ============================================================================
# Assertions
# ============================================================================


def check_assertion(assertion: Assertion, context: EvalContext) -> AssertionResult:
    """Check a single assertion against the eval context."""
    atype = assertion.type
    args = assertion.args

    if atype == "tool_called":
        name = args.get("name", "")
        called_names = [c["name"] for c in context.tool_calls]
        passed = name in called_names
        return AssertionResult(
            assertion=assertion,
            passed=passed,
            message=f"Tool '{name}' {'was' if passed else 'was NOT'} called",
        )

    elif atype == "tool_not_called":
        name = args.get("name", "")
        called_names = [c["name"] for c in context.tool_calls]
        passed = name not in called_names
        return AssertionResult(
            assertion=assertion,
            passed=passed,
            message=f"Tool '{name}' {'was NOT' if passed else 'WAS'} called (expected not called)",
        )

    elif atype == "output_contains":
        text = args.get("text", "")
        passed = text in context.final_output
        return AssertionResult(
            assertion=assertion,
            passed=passed,
            message=f"Output {'contains' if passed else 'does NOT contain'} '{text[:50]}'",
        )

    elif atype == "tool_input_matches":
        name = args.get("name", "")
        partial = args.get("partial", {})
        matching_calls = [c for c in context.tool_calls if c["name"] == name]
        passed = False
        for call in matching_calls:
            if all(call["input"].get(k) == v for k, v in partial.items()):
                passed = True
                break
        return AssertionResult(
            assertion=assertion,
            passed=passed,
            message=f"Tool '{name}' input {'matches' if passed else 'does NOT match'} {partial}",
        )

    elif atype == "turn_count_lte":
        n = int(args.get("n", 999))
        passed = context.turn_count <= n
        return AssertionResult(
            assertion=assertion,
            passed=passed,
            message=f"Turn count {context.turn_count} {'<=' if passed else '>'} {n}",
        )

    else:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            message=f"Unknown assertion type: {atype}",
        )


@dataclass
class AssertionResult:
    """Result of a single assertion check."""

    assertion: Assertion
    passed: bool
    message: str = ""


@dataclass
class EvalContext:
    """Accumulated context from an eval run for assertion checking."""

    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    final_output: str = ""
    turn_count: int = 0


# ============================================================================
# Runner — EvalRunner
# ============================================================================


@dataclass
class EvalResult:
    """Result of running an eval scenario."""

    scenario_id: str
    passed: bool
    assertion_results: list[AssertionResult] = field(default_factory=list)
    error: str | None = None
    turn_count: int = 0

    def summary(self) -> str:
        """Human-readable summary."""
        status = "PASS" if self.passed else "FAIL"
        lines = [f"{status} [{self.scenario_id}]"]
        if self.error:
            lines.append(f"  ERROR: {self.error}")
        for ar in self.assertion_results:
            mark = "✓" if ar.passed else "✗"
            lines.append(f"  {mark} {ar.message}")
        return "\n".join(lines)


class EvalRunner:
    """Runs eval scenarios using mock tools and scripted LLM.

    The runner simulates the query_loop by:
    1. Feeding user turns to the ScriptedLLMClient
    2. Executing tool calls through MockToolRegistry
    3. Collecting results for assertion checking

    Does NOT call the real query_loop — this ensures eval runs are
    deterministic and fast (no real API calls, no real tool execution).
    """

    async def run(self, scenario: EvalScenario) -> EvalResult:
        """Execute a scenario and return results."""
        try:
            return await self._run_inner(scenario)
        except Exception as e:  # noqa: BLE001
            return EvalResult(
                scenario_id=scenario.id,
                passed=False,
                error=str(e),
            )

    async def _run_inner(self, scenario: EvalScenario) -> EvalResult:
        """Core eval loop."""
        mock_registry = MockToolRegistry(scenario.tool_mocks)
        llm = ScriptedLLMClient(scenario.scripted_responses)

        final_output_parts: list[str] = []
        turn_count = 0

        # Process each scripted response (simulates query_loop turns)
        for response_idx, scripted in enumerate(scenario.scripted_responses):
            turn_count += 1

            # Simulate streaming the response
            from cc.core.events import TextDelta, ToolUseStart, TurnComplete

            # Execute any tool calls in this response
            for tc in scripted.tool_calls:
                tool_name = tc.get("name", "")
                tool_input = tc.get("input", {})
                result = await mock_registry.execute(tool_name, tool_input)
                # Tool result would feed back into next turn (simulated)

            # Accumulate text output
            if scripted.content:
                final_output_parts.append(scripted.content)

        # Build eval context
        context = EvalContext(
            tool_calls=mock_registry.call_log,
            final_output="".join(final_output_parts),
            turn_count=turn_count,
        )

        # Check assertions
        assertion_results = [
            check_assertion(a, context) for a in scenario.assertions
        ]

        all_passed = all(ar.passed for ar in assertion_results)

        return EvalResult(
            scenario_id=scenario.id,
            passed=all_passed,
            assertion_results=assertion_results,
            turn_count=turn_count,
        )


# ============================================================================
# CLI integration helper
# ============================================================================


async def run_eval_cli(pattern: str) -> int:
    """Run eval scenarios matching a glob pattern.

    Returns exit code: 0 if all pass, 1 if any fail.
    """
    from pathlib import Path
    import glob as glob_mod

    paths = sorted(glob_mod.glob(pattern))
    if not paths:
        print(f"No eval scenarios found matching: {pattern}")
        return 1

    runner = EvalRunner()
    total = 0
    passed = 0
    failed = 0

    for path in paths:
        scenario = EvalScenario.from_yaml(path)
        result = await runner.run(scenario)
        total += 1
        if result.passed:
            passed += 1
        else:
            failed += 1
        print(result.summary())

    print(f"\n{'='*40}")
    print(f"Total: {total} | Passed: {passed} | Failed: {failed}")
    return 0 if failed == 0 else 1
