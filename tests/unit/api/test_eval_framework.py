"""Tests for cc.eval_framework — EvalScenario, MockToolRegistry, EvalRunner."""

from __future__ import annotations

import pytest

from cc.eval_framework import (
    Assertion,
    AssertionResult,
    EvalContext,
    EvalResult,
    EvalRunner,
    EvalScenario,
    MockToolRegistry,
    MockToolResult,
    ScriptedLLMClient,
    ScriptedResponse,
    ToolMockSpec,
    Turn,
    check_assertion,
)


class TestEvalScenario:
    def test_from_dict_basic(self) -> None:
        data = {
            "id": "test-1",
            "description": "A test scenario",
            "turns": [{"role": "user", "content": "Hello"}],
            "tool_mocks": {
                "read_file": {"returns": "file content here"},
                "bash": {"raises": "permission denied"},
            },
            "scripted_responses": [
                {"content": "I'll read that file", "tool_calls": [{"name": "read_file", "input": {"path": "a.txt"}}]},
                "Here's the summary",
            ],
            "assertions": [
                {"type": "tool_called", "name": "read_file"},
                {"type": "tool_not_called", "name": "bash"},
                {"type": "output_contains", "text": "summary"},
            ],
        }
        scenario = EvalScenario.from_dict(data)
        assert scenario.id == "test-1"
        assert len(scenario.turns) == 1
        assert len(scenario.tool_mocks) == 2
        assert scenario.tool_mocks["read_file"].returns == "file content here"
        assert scenario.tool_mocks["bash"].raises == "permission denied"
        assert len(scenario.scripted_responses) == 2
        assert scenario.scripted_responses[0].tool_calls[0]["name"] == "read_file"
        assert scenario.scripted_responses[1].content == "Here's the summary"
        assert len(scenario.assertions) == 3

    def test_from_dict_minimal(self) -> None:
        data = {"id": "minimal"}
        scenario = EvalScenario.from_dict(data)
        assert scenario.id == "minimal"
        assert scenario.turns == []
        assert scenario.tool_mocks == {}
        assert scenario.assertions == []


class TestToolMockSpec:
    def test_from_dict_with_returns(self) -> None:
        spec = ToolMockSpec.from_dict({"returns": "hello"})
        assert spec.returns == "hello"
        assert spec.raises is None
        assert spec.call_through is False

    def test_from_dict_string_shorthand(self) -> None:
        spec = ToolMockSpec.from_dict("quick result")
        assert spec.returns == "quick result"

    def test_from_dict_raises(self) -> None:
        spec = ToolMockSpec.from_dict({"raises": "error msg"})
        assert spec.raises == "error msg"


class TestMockToolRegistry:
    @pytest.mark.asyncio
    async def test_execute_returns(self) -> None:
        registry = MockToolRegistry({"read_file": ToolMockSpec(returns="content")})
        result = await registry.execute("read_file", {"path": "a.txt"})
        assert result.content == "content"
        assert not result.is_error
        assert len(registry.call_log) == 1
        assert registry.call_log[0]["name"] == "read_file"

    @pytest.mark.asyncio
    async def test_execute_raises(self) -> None:
        registry = MockToolRegistry({"bash": ToolMockSpec(raises="denied")})
        result = await registry.execute("bash", {"command": "rm -rf /"})
        assert result.is_error
        assert result.content == "denied"

    @pytest.mark.asyncio
    async def test_execute_unmocked_tool(self) -> None:
        registry = MockToolRegistry({})
        result = await registry.execute("unknown_tool", {})
        assert result.is_error
        assert "not mocked" in result.content

    @pytest.mark.asyncio
    async def test_call_log_accumulates(self) -> None:
        registry = MockToolRegistry({"a": ToolMockSpec(returns="x"), "b": ToolMockSpec(returns="y")})
        await registry.execute("a", {"k": 1})
        await registry.execute("b", {"k": 2})
        await registry.execute("a", {"k": 3})
        assert len(registry.call_log) == 3


class TestScriptedLLMClient:
    @pytest.mark.asyncio
    async def test_streams_scripted_response(self) -> None:
        from cc.core.events import TextDelta, TurnComplete

        client = ScriptedLLMClient([ScriptedResponse(content="Hello world")])
        events = [e async for e in client.stream()]
        types = [type(e).__name__ for e in events]
        assert "TextDelta" in types
        assert "TurnComplete" in types

    @pytest.mark.asyncio
    async def test_tool_calls_emitted(self) -> None:
        from cc.core.events import ToolUseStart

        client = ScriptedLLMClient([
            ScriptedResponse(tool_calls=[{"name": "bash", "input": {"command": "ls"}}]),
        ])
        events = [e async for e in client.stream()]
        tool_starts = [e for e in events if isinstance(e, ToolUseStart)]
        assert len(tool_starts) == 1
        assert tool_starts[0].tool_name == "bash"

    @pytest.mark.asyncio
    async def test_exhausted_responses(self) -> None:
        from cc.core.events import TextDelta

        client = ScriptedLLMClient([])
        events = [e async for e in client.stream()]
        text_deltas = [e for e in events if isinstance(e, TextDelta)]
        assert any("no more scripted" in e.text for e in text_deltas)


class TestAssertions:
    def test_tool_called_pass(self) -> None:
        ctx = EvalContext(tool_calls=[{"name": "read_file", "input": {}}])
        result = check_assertion(Assertion(type="tool_called", args={"name": "read_file"}), ctx)
        assert result.passed

    def test_tool_called_fail(self) -> None:
        ctx = EvalContext(tool_calls=[])
        result = check_assertion(Assertion(type="tool_called", args={"name": "read_file"}), ctx)
        assert not result.passed

    def test_tool_not_called_pass(self) -> None:
        ctx = EvalContext(tool_calls=[{"name": "read_file", "input": {}}])
        result = check_assertion(Assertion(type="tool_not_called", args={"name": "bash"}), ctx)
        assert result.passed

    def test_output_contains_pass(self) -> None:
        ctx = EvalContext(final_output="Here is the summary of the file")
        result = check_assertion(Assertion(type="output_contains", args={"text": "summary"}), ctx)
        assert result.passed

    def test_output_contains_fail(self) -> None:
        ctx = EvalContext(final_output="Hello world")
        result = check_assertion(Assertion(type="output_contains", args={"text": "summary"}), ctx)
        assert not result.passed

    def test_tool_input_matches_pass(self) -> None:
        ctx = EvalContext(tool_calls=[{"name": "read_file", "input": {"path": "/tmp/a.txt", "encoding": "utf-8"}}])
        result = check_assertion(
            Assertion(type="tool_input_matches", args={"name": "read_file", "partial": {"path": "/tmp/a.txt"}}),
            ctx,
        )
        assert result.passed

    def test_tool_input_matches_fail(self) -> None:
        ctx = EvalContext(tool_calls=[{"name": "read_file", "input": {"path": "/other.txt"}}])
        result = check_assertion(
            Assertion(type="tool_input_matches", args={"name": "read_file", "partial": {"path": "/tmp/a.txt"}}),
            ctx,
        )
        assert not result.passed

    def test_turn_count_lte_pass(self) -> None:
        ctx = EvalContext(turn_count=3)
        result = check_assertion(Assertion(type="turn_count_lte", args={"n": 5}), ctx)
        assert result.passed

    def test_turn_count_lte_fail(self) -> None:
        ctx = EvalContext(turn_count=10)
        result = check_assertion(Assertion(type="turn_count_lte", args={"n": 5}), ctx)
        assert not result.passed

    def test_unknown_assertion_fails(self) -> None:
        ctx = EvalContext()
        result = check_assertion(Assertion(type="nonexistent_check", args={}), ctx)
        assert not result.passed


class TestEvalRunner:
    @pytest.mark.asyncio
    async def test_run_passing_scenario(self) -> None:
        scenario = EvalScenario.from_dict({
            "id": "pass-test",
            "tool_mocks": {"read_file": {"returns": "file content"}},
            "scripted_responses": [
                {"content": "Let me read that", "tool_calls": [{"name": "read_file", "input": {"path": "a.txt"}}]},
                {"content": "Here's the summary of file content"},
            ],
            "assertions": [
                {"type": "tool_called", "name": "read_file"},
                {"type": "output_contains", "text": "summary"},
                {"type": "turn_count_lte", "n": 5},
            ],
        })
        runner = EvalRunner()
        result = await runner.run(scenario)
        assert result.passed
        assert result.scenario_id == "pass-test"
        assert all(ar.passed for ar in result.assertion_results)

    @pytest.mark.asyncio
    async def test_run_failing_scenario(self) -> None:
        scenario = EvalScenario.from_dict({
            "id": "fail-test",
            "tool_mocks": {},
            "scripted_responses": [{"content": "I cannot help"}],
            "assertions": [
                {"type": "tool_called", "name": "bash"},  # will fail
            ],
        })
        runner = EvalRunner()
        result = await runner.run(scenario)
        assert not result.passed

    @pytest.mark.asyncio
    async def test_run_empty_scenario(self) -> None:
        scenario = EvalScenario.from_dict({"id": "empty", "assertions": []})
        runner = EvalRunner()
        result = await runner.run(scenario)
        # No assertions = vacuously true
        assert result.passed

    def test_eval_result_summary(self) -> None:
        result = EvalResult(
            scenario_id="test-1",
            passed=True,
            assertion_results=[
                AssertionResult(assertion=Assertion(type="tool_called", args={}), passed=True, message="ok"),
            ],
        )
        summary = result.summary()
        assert "PASS" in summary
        assert "test-1" in summary
