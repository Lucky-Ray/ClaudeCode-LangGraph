"""Tests for BashTool.

Verifies T4.3: Command execution, timeout, truncation, concurrency safety.
"""


import sys
from dataclasses import dataclass

from cc.config import load_config
from cc.langgraph.tool_node import CCToolNode
from cc.langgraph.tools import build_tool_list
from cc.langgraph.tools.bash import BashTool as LangGraphBashTool
from cc.tools.bash.bash_tool import BashTool
from cc.tools.bash.backend import (
    BashExecutionResult,
    DockerSandboxBackend,
    DockerSandboxConfig,
    RestrictedBashPolicy,
    RestrictedSubprocessBackend,
    assess_sandbox_readiness,
    build_docker_run_command,
    clear_docker_probe_cache,
    create_bash_backend_from_config,
    probe_docker_available,
    render_bash_result,
)
from cc.tools.artifacts import (
    externalize_text_if_large,
    read_text_artifact,
    store_text_artifact,
)
from cc.tracing.span import SpanContext, SpanExporter, configure_tracing


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, int]] = []

    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        self.calls.append((command, cwd, timeout_ms))
        return BashExecutionResult(stdout="sandboxed\n", exit_code=0)


class FailingBackend:
    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        return BashExecutionResult(stderr="docker missing", exit_code=127)


class CollectingExporter(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[SpanContext] = []

    def export(self, span: SpanContext) -> None:
        self.spans.append(span)


class FakeArtifactTool:
    name = "FakeArtifact"

    async def ainvoke_with_metadata(self, tool_input: dict[str, object]) -> dict[str, object]:
        return {
            "content": "preview\n\n... artifact",
            "metadata": {
                "is_error": False,
                "artifact": {
                    "artifact_id": "a1",
                    "uri": "artifact://a1",
                    "path": "/tmp/a1.txt",
                    "size_bytes": 123,
                },
            },
        }


@dataclass
class FakeConfig:
    bash_backend: str = "local"
    bash_sandbox_allowed_commands: list[str] | None = None
    bash_sandbox_denied_commands: list[str] | None = None
    bash_sandbox_max_timeout_ms: int = 120000
    bash_sandbox_use_temp_workdir: bool = True
    bash_sandbox_inherit_cwd: bool = False
    bash_sandbox_scrub_proxy_env: bool = True
    bash_docker_image: str = "python:3.12-slim"
    bash_docker_network: str = "none"
    bash_docker_memory: str | None = None
    bash_docker_cpus: str | None = None


class TestBashTool:
    async def test_echo_hello(self) -> None:
        tool = BashTool()
        result = await tool.execute({"command": "echo hello"})
        assert result.content.strip() == "hello"
        assert result.is_error is False

    async def test_exit_code(self) -> None:
        tool = BashTool()
        result = await tool.execute({"command": "exit 1"})
        assert result.is_error is True
        assert "Exit code: 1" in result.content

    async def test_utf8(self) -> None:
        tool = BashTool()
        result = await tool.execute({"command": "echo '你好'"})
        assert "你好" in result.content

    async def test_timeout(self) -> None:
        tool = BashTool()
        result = await tool.execute({
            "command": f'"{sys.executable}" -c "import time; time.sleep(100)"',
            "timeout": 1000,
        })
        assert result.is_error is True
        assert "timed out" in result.content.lower()

    async def test_empty_command(self) -> None:
        tool = BashTool()
        result = await tool.execute({"command": ""})
        assert result.is_error is True

    async def test_stderr_captured(self) -> None:
        tool = BashTool()
        result = await tool.execute({"command": "echo error >&2"})
        assert "error" in result.content

    def test_concurrency_safe_ls(self) -> None:
        tool = BashTool()
        assert tool.is_concurrency_safe({"command": "ls"}) is True

    def test_concurrency_safe_git_status(self) -> None:
        """FIX check.md #2: git status must be detected as read-only."""
        tool = BashTool()
        assert tool.is_concurrency_safe({"command": "git status"}) is True
        assert tool.is_concurrency_safe({"command": "git log --oneline"}) is True
        assert tool.is_concurrency_safe({"command": "git diff HEAD"}) is True

    def test_concurrency_unsafe_git_push(self) -> None:
        """git push is not read-only."""
        tool = BashTool()
        assert tool.is_concurrency_safe({"command": "git push origin main"}) is False
        assert tool.is_concurrency_safe({"command": "git commit -m 'x'"}) is False

    def test_concurrency_unsafe_rm(self) -> None:
        tool = BashTool()
        assert tool.is_concurrency_safe({"command": "rm -rf /"}) is False

    async def test_cwd(self, tmp_path: object) -> None:
        from pathlib import Path
        cwd = Path(str(tmp_path))
        marker = cwd / "cwd_marker.txt"
        marker.write_text("ok")
        tool = BashTool(cwd=str(cwd))
        result = await tool.execute({
            "command": (
                f'"{sys.executable}" -c '
                '"from pathlib import Path; print(Path(\'cwd_marker.txt\').read_text())"'
            )
        })
        assert "ok" in result.content

    async def test_backend_can_be_injected(self) -> None:
        backend = FakeBackend()
        tool = BashTool(cwd="/tmp/work", backend=backend)
        result = await tool.execute({"command": "echo ignored", "timeout": 1234})

        assert result.content == "sandboxed\n"
        assert result.is_error is False
        assert backend.calls == [("echo ignored", "/tmp/work", 1234)]


class TestRestrictedSubprocessBackend:
    async def test_denies_configured_commands(self) -> None:
        backend = RestrictedSubprocessBackend()
        tool = BashTool(backend=backend)

        result = await tool.execute({"command": "rm -rf /"})

        assert result.is_error is True
        assert "command denied by sandbox policy: rm" in result.content

        raw = await backend.run("rm -rf /", cwd=None, timeout_ms=1000)
        assert raw.sandbox is not None
        assert raw.sandbox.allowed is False
        assert raw.sandbox.backend == "restricted"

    async def test_sandbox_readiness_local_is_degraded(self) -> None:
        readiness = await assess_sandbox_readiness(FakeConfig(bash_backend="local"))

        assert readiness.backend == "local"
        assert readiness.status == "degraded"
        assert readiness.reasons

    async def test_sandbox_readiness_restricted_is_degraded(self) -> None:
        readiness = await assess_sandbox_readiness(FakeConfig(bash_backend="restricted"))

        assert readiness.backend == "restricted"
        assert readiness.status == "degraded"

    async def test_allowed_commands_gate_execution(self) -> None:
        backend = RestrictedSubprocessBackend(
            RestrictedBashPolicy(allowed_commands=("echo",))
        )
        tool = BashTool(backend=backend)

        result = await tool.execute({"command": "python -V"})

        assert result.is_error is True
        assert "command not allowed by sandbox policy" in result.content

    async def test_uses_temp_workdir_by_default(self, tmp_path: object) -> None:
        from pathlib import Path

        cwd = Path(str(tmp_path))
        backend = RestrictedSubprocessBackend()
        tool = BashTool(cwd=str(cwd), backend=backend)

        result = await tool.execute({
            "command": (
                f'"{sys.executable}" -c '
                '"from pathlib import Path; print(Path.cwd())"'
            )
        })

        assert result.is_error is False
        assert Path(result.content.strip()) != cwd
        assert Path(result.content.strip()).name.startswith("cc-bash-sandbox-")

        raw = await backend.run(
            f'"{sys.executable}" -c "print(123)"',
            cwd=str(cwd),
            timeout_ms=1000,
        )
        assert raw.sandbox is not None
        assert raw.sandbox.allowed is True
        assert raw.sandbox.effective_cwd is not None
        assert Path(raw.sandbox.effective_cwd).name.startswith("cc-bash-sandbox-")

    async def test_inherit_cwd_can_be_enabled(self, tmp_path: object) -> None:
        from pathlib import Path

        cwd = Path(str(tmp_path))
        marker = cwd / "sandbox_marker.txt"
        marker.write_text("ok")
        backend = RestrictedSubprocessBackend(
            RestrictedBashPolicy(inherit_cwd_when_provided=True)
        )
        tool = BashTool(cwd=str(cwd), backend=backend)

        result = await tool.execute({
            "command": (
                f'"{sys.executable}" -c '
                '"from pathlib import Path; print(Path(\'sandbox_marker.txt\').read_text())"'
            )
        })

        assert result.is_error is False
        assert "ok" in result.content

    async def test_policy_caps_timeout(self) -> None:
        backend = RestrictedSubprocessBackend(
            RestrictedBashPolicy(max_timeout_ms=10)
        )
        tool = BashTool(backend=backend)

        result = await tool.execute({
            "command": f'"{sys.executable}" -c "import time; time.sleep(1)"',
            "timeout": 1000,
        })

        assert result.is_error is True
        assert "timed out after 10ms" in result.content


class TestLangGraphBashTool:
    async def test_backend_can_be_injected(self) -> None:
        backend = FakeBackend()
        tool = LangGraphBashTool(cwd="/tmp/work", backend=backend)

        result = await tool._arun("echo ignored", timeout=1234)

        assert result == "sandboxed\n"
        assert backend.calls == [("echo ignored", "/tmp/work", 1234)]


class TestBashBackendFactory:
    def test_config_defaults_to_local_backend(self, monkeypatch) -> None:
        monkeypatch.delenv("CC_BASH_BACKEND", raising=False)
        cfg = load_config()

        assert cfg.bash_backend == "local"
        assert create_bash_backend_from_config(cfg) is None

    def test_config_reads_restricted_backend_env(self, monkeypatch) -> None:
        monkeypatch.setenv("CC_BASH_BACKEND", "restricted")
        monkeypatch.setenv("CC_BASH_SANDBOX_ALLOWED_COMMANDS", "echo,python")
        monkeypatch.setenv("CC_BASH_SANDBOX_MAX_TIMEOUT_MS", "42")
        monkeypatch.setenv("CC_TOOL_ARTIFACT_THRESHOLD_BYTES", "12345")

        cfg = load_config()
        backend = create_bash_backend_from_config(cfg)

        assert cfg.bash_backend == "restricted"
        assert cfg.bash_sandbox_allowed_commands == ["echo", "python"]
        assert cfg.bash_sandbox_max_timeout_ms == 42
        assert cfg.tool_artifact_threshold_bytes == 12345
        assert isinstance(backend, RestrictedSubprocessBackend)

    def test_build_tool_list_injects_bash_backend(self) -> None:
        backend = FakeBackend()

        tools = build_tool_list(cwd="/tmp/work", bash_backend=backend)
        bash_tool = next(tool for tool in tools if tool.name == "Bash")

        assert bash_tool.backend is backend


class TestDockerSandboxBackend:
    def test_builds_docker_run_command(self) -> None:
        command = build_docker_run_command(
            "echo hello",
            cwd="/tmp/project",
            config=DockerSandboxConfig(
                image="python:3.12-slim",
                network="none",
                memory="128m",
                cpus="0.5",
            ),
        )

        assert "docker run --rm" in command
        assert "--network none" in command
        assert "--memory 128m" in command
        assert "--cpus 0.5" in command
        assert "--read-only" in command
        assert "--cap-drop ALL" in command
        assert "--security-opt no-new-privileges" in command
        assert "--tmpfs" in command
        assert "python:3.12-slim" in command
        assert "echo hello" in command

    async def test_docker_backend_uses_runner_without_requiring_docker(self) -> None:
        runner = FakeBackend()
        backend = DockerSandboxBackend(runner=runner)

        result = await backend.run("echo hello", cwd="/tmp/project", timeout_ms=1234)

        assert result.stdout == "sandboxed\n"
        assert runner.calls[0] == ("docker --version", None, 3000)
        assert runner.calls[1][0].startswith("docker run --rm")
        assert runner.calls[1][1] is None
        assert runner.calls[1][2] == 1234
        assert result.sandbox is not None
        assert result.sandbox.backend == "docker"
        assert result.sandbox.allowed is True

    async def test_docker_backend_applies_policy_before_runner(self) -> None:
        runner = FakeBackend()
        backend = DockerSandboxBackend(runner=runner)

        result = await backend.run("rm -rf /", cwd="/tmp/project", timeout_ms=1234)

        assert result.error is not None
        assert runner.calls == []
        assert result.sandbox is not None
        assert result.sandbox.allowed is False

    async def test_docker_backend_fails_gracefully_when_unavailable(self) -> None:
        backend = DockerSandboxBackend(runner=FailingBackend())

        result = await backend.run("echo hello", cwd="/tmp/project", timeout_ms=1234)

        assert result.error == "docker unavailable: docker missing"
        assert result.sandbox is not None
        assert result.sandbox.backend == "docker"
        assert result.sandbox.allowed is False

    async def test_probe_docker_available_reports_failure(self) -> None:
        clear_docker_probe_cache()
        available, reason = await probe_docker_available(FailingBackend())

        assert available is False
        assert reason == "docker unavailable: docker missing"

    async def test_probe_docker_available_uses_cache(self) -> None:
        clear_docker_probe_cache()
        runner = FakeBackend()

        first = await probe_docker_available(runner)
        second = await probe_docker_available(runner)

        assert first == (True, None)
        assert second == (True, None)
        assert runner.calls == [("docker --version", None, 3000)]


class TestBashSandboxToolNodeIntegration:
    async def test_tool_node_records_sandbox_metadata(self) -> None:
        tool = LangGraphBashTool(backend=RestrictedSubprocessBackend())
        node = CCToolNode(tools=[tool])
        records: list[dict[str, object]] = []

        msg = await node._execute_one(
            {"id": "tc1", "name": "Bash", "args": {"command": "rm -rf /"}},
            tool_call_records=records,
        )

        assert msg.status == "error"
        assert records[0]["error"] is True
        sandbox = records[0]["sandbox"]
        assert isinstance(sandbox, dict)
        assert sandbox["backend"] == "restricted"
        assert sandbox["allowed"] is False

    async def test_tool_node_emits_sandbox_span_attributes(self) -> None:
        exporter = CollectingExporter()
        configure_tracing(exporter)
        try:
            tool = LangGraphBashTool(backend=RestrictedSubprocessBackend())
            node = CCToolNode(tools=[tool])

            await node._execute_one({
                "id": "tc1",
                "name": "Bash",
                "args": {"command": "rm -rf /"},
            })
        finally:
            configure_tracing()

        span = next(span for span in exporter.spans if span.name == "tool.execute")
        assert span.attributes["tool_name"] == "Bash"
        assert span.attributes["bash.sandbox.backend"] == "restricted"
        assert span.attributes["bash.sandbox.allowed"] is False
        assert span.attributes["bash.sandbox.reason"] == "command denied by sandbox policy: rm"

    async def test_tool_node_records_artifact_metadata(self) -> None:
        node = CCToolNode(tools=[FakeArtifactTool()])  # type: ignore[list-item]
        records: list[dict[str, object]] = []

        msg = await node._execute_one(
            {"id": "tc1", "name": "FakeArtifact", "args": {}},
            tool_call_records=records,
        )

        assert msg.status == "success"
        artifact = records[0]["artifact"]
        assert isinstance(artifact, dict)
        assert artifact["uri"] == "artifact://a1"
        assert artifact["size_bytes"] == 123

    async def test_tool_node_emits_artifact_span_attributes(self) -> None:
        exporter = CollectingExporter()
        configure_tracing(exporter)
        try:
            node = CCToolNode(tools=[FakeArtifactTool()])  # type: ignore[list-item]
            await node._execute_one({"id": "tc1", "name": "FakeArtifact", "args": {}})
        finally:
            configure_tracing()

        span = next(span for span in exporter.spans if span.name == "tool.execute")
        assert span.attributes["tool.artifact.uri"] == "artifact://a1"
        assert span.attributes["tool.artifact.size_bytes"] == 123


class TestToolOutputArtifacts:
    def test_store_and_read_text_artifact(self, tmp_path) -> None:
        artifact = store_text_artifact("abcdef", base_dir=str(tmp_path))

        assert artifact.uri.startswith("artifact://")
        excerpt = read_text_artifact(artifact.uri, base_dir=str(tmp_path), offset=2, limit=3)
        assert excerpt.startswith("cde")
        assert "artifact truncated" in excerpt

    def test_externalize_text_if_large(self, tmp_path) -> None:
        rendered, artifact = externalize_text_if_large(
            "x" * 100,
            threshold_bytes=10,
            preview_chars=5,
            base_dir=str(tmp_path),
        )

        assert artifact is not None
        assert artifact.uri in rendered
        assert read_text_artifact(artifact.artifact_id, base_dir=str(tmp_path)) == "x" * 100

    def test_bash_render_externalizes_large_output(self) -> None:
        content, is_error = render_bash_result(
            BashExecutionResult(stdout="x" * 100, exit_code=0),
            max_output_bytes=10,
        )

        assert is_error is False
        assert "artifact://" in content
        assert "full output externalized" in content

    def test_build_tool_list_registers_artifact_read(self) -> None:
        tools = build_tool_list()

        assert any(tool.name == "ArtifactRead" for tool in tools)
