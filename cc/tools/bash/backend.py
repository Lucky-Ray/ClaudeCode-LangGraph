"""Bash execution backends.

The first backend keeps the current local subprocess behavior. The protocol is
the stable extension point for adding isolated runners such as Docker or a
remote sandbox.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from cc.tools.artifacts import externalize_text_if_large

MAX_OUTPUT_BYTES = 200_000
DEFAULT_TIMEOUT_MS = 120_000
MAX_TIMEOUT_MS = 600_000
DOCKER_PROBE_CACHE_TTL_SECONDS = 30.0
_docker_probe_cache: dict[str, tuple[float, tuple[bool, str | None]]] = {}


@dataclass(slots=True)
class BashExecutionResult:
    """Raw result returned by a Bash execution backend."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    error: str | None = None
    sandbox: "BashSandboxDecision | None" = None


@dataclass(frozen=True, slots=True)
class BashSandboxDecision:
    """Decision metadata emitted by sandbox-aware Bash backends."""

    backend: str
    allowed: bool
    reason: str | None = None
    effective_cwd: str | None = None
    timeout_ms: int = DEFAULT_TIMEOUT_MS


@dataclass(frozen=True, slots=True)
class RestrictedBashPolicy:
    """Policy knobs for the local restricted Bash backend.

    This is not a hard security boundary like a container. It provides a small,
    explicit gate before execution and keeps commands away from the caller cwd by
    default so a stronger backend can be swapped in without changing tools.
    """

    allowed_commands: tuple[str, ...] = ()
    denied_commands: tuple[str, ...] = (
        "rm",
        "rmdir",
        "del",
        "erase",
        "format",
        "shutdown",
        "reboot",
    )
    max_timeout_ms: int = DEFAULT_TIMEOUT_MS
    use_temp_workdir: bool = True
    inherit_cwd_when_provided: bool = False
    scrub_proxy_env: bool = True

    def check_command(self, command: str) -> str | None:
        """Return a denial reason, or None when the command is allowed."""
        executable = _first_command_word(command)
        if not executable:
            return "empty command"

        denied = {item.lower() for item in self.denied_commands}
        if executable in denied:
            return f"command denied by sandbox policy: {executable}"

        allowed = {item.lower() for item in self.allowed_commands}
        if allowed and executable not in allowed:
            return f"command not allowed by sandbox policy: {executable}"

        return None


class BashExecutionBackend(Protocol):
    """Async backend used by Bash tools to execute shell commands."""

    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        ...


class LocalSubprocessBackend:
    """Execute commands on the local machine with asyncio subprocesses."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self._env = env

    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        shell_command = command
        if sys.platform == "win32":
            shell_command = f"chcp 65001 >nul 2>&1 && {command}"

        proc = await asyncio.create_subprocess_shell(
            shell_command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=self._env,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_ms / 1000.0,
            )
        except TimeoutError:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except (TimeoutError, ProcessLookupError):
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            return BashExecutionResult(
                timed_out=True,
                timeout_ms=timeout_ms,
                exit_code=proc.returncode or -1,
            )

        return BashExecutionResult(
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stderr=stderr_bytes.decode("utf-8", errors="replace"),
            exit_code=proc.returncode or 0,
            timeout_ms=timeout_ms,
        )


class RestrictedSubprocessBackend:
    """Local subprocess backend with lightweight sandbox policy checks."""

    def __init__(self, policy: RestrictedBashPolicy | None = None) -> None:
        self._policy = policy or RestrictedBashPolicy()

    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        denial_reason = self._policy.check_command(command)
        if denial_reason:
            return BashExecutionResult(
                error=denial_reason,
                timeout_ms=timeout_ms,
                sandbox=BashSandboxDecision(
                    backend="restricted",
                    allowed=False,
                    reason=denial_reason,
                    effective_cwd=cwd,
                    timeout_ms=timeout_ms,
                ),
            )

        effective_timeout_ms = min(
            clamp_timeout_ms(timeout_ms),
            clamp_timeout_ms(self._policy.max_timeout_ms),
        )
        env = _scrubbed_env() if self._policy.scrub_proxy_env else None

        if self._policy.use_temp_workdir and not (
            cwd and self._policy.inherit_cwd_when_provided
        ):
            with TemporaryDirectory(prefix="cc-bash-sandbox-") as temp_dir:
                result = await LocalSubprocessBackend(env=env).run(
                    command,
                    cwd=temp_dir,
                    timeout_ms=effective_timeout_ms,
                )
                result.sandbox = BashSandboxDecision(
                    backend="restricted",
                    allowed=True,
                    effective_cwd=temp_dir,
                    timeout_ms=effective_timeout_ms,
                )
                return result

        result = await LocalSubprocessBackend(env=env).run(
            command,
            cwd=cwd,
            timeout_ms=effective_timeout_ms,
        )
        result.sandbox = BashSandboxDecision(
            backend="restricted",
            allowed=True,
            effective_cwd=cwd,
            timeout_ms=effective_timeout_ms,
        )
        return result


@dataclass(frozen=True, slots=True)
class DockerSandboxConfig:
    """Configuration for Docker-backed Bash command execution."""

    image: str = "python:3.12-slim"
    network: str = "none"
    workdir: str = "/workspace"
    memory: str | None = None
    cpus: str | None = None
    extra_args: tuple[str, ...] = (
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
    )
    policy: RestrictedBashPolicy = field(default_factory=RestrictedBashPolicy)


@dataclass(frozen=True, slots=True)
class SandboxReadiness:
    """Runtime readiness assessment for the selected Bash sandbox."""

    backend: str
    status: str
    reasons: tuple[str, ...] = ()
    docker_available: bool | None = None
    docker_error: str | None = None
    image: str | None = None
    network: str | None = None
    memory: str | None = None
    cpus: str | None = None
    hardened: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "status": self.status,
            "reasons": list(self.reasons),
            "docker_available": self.docker_available,
            "docker_error": self.docker_error,
            "image": self.image,
            "network": self.network,
            "memory": self.memory,
            "cpus": self.cpus,
            "hardened": self.hardened,
        }


class DockerSandboxBackend:
    """Run commands through `docker run` while reusing Bash sandbox policy."""

    def __init__(
        self,
        config: DockerSandboxConfig | None = None,
        runner: BashExecutionBackend | None = None,
        probe_runner: BashExecutionBackend | None = None,
    ) -> None:
        self._config = config or DockerSandboxConfig()
        self._runner = runner or LocalSubprocessBackend()
        self._probe_runner = probe_runner or self._runner

    async def run(
        self,
        command: str,
        *,
        cwd: str | None,
        timeout_ms: int,
    ) -> BashExecutionResult:
        denial_reason = self._config.policy.check_command(command)
        if denial_reason:
            return BashExecutionResult(
                error=denial_reason,
                timeout_ms=timeout_ms,
                sandbox=BashSandboxDecision(
                    backend="docker",
                    allowed=False,
                    reason=denial_reason,
                    effective_cwd=cwd,
                    timeout_ms=timeout_ms,
                ),
            )

        effective_timeout_ms = min(
            clamp_timeout_ms(timeout_ms),
            clamp_timeout_ms(self._config.policy.max_timeout_ms),
        )
        available, reason = await probe_docker_available(self._probe_runner)
        if not available:
            return BashExecutionResult(
                error=reason or "docker backend unavailable",
                timeout_ms=effective_timeout_ms,
                sandbox=BashSandboxDecision(
                    backend="docker",
                    allowed=False,
                    reason=reason or "docker backend unavailable",
                    effective_cwd=cwd,
                    timeout_ms=effective_timeout_ms,
                ),
            )

        docker_command = build_docker_run_command(command, cwd=cwd, config=self._config)
        result = await self._runner.run(
            docker_command,
            cwd=None,
            timeout_ms=effective_timeout_ms,
        )
        result.sandbox = BashSandboxDecision(
            backend="docker",
            allowed=True,
            effective_cwd=self._config.workdir if cwd else None,
            timeout_ms=effective_timeout_ms,
        )
        return result


async def probe_docker_available(
    runner: BashExecutionBackend | None = None,
    *,
    timeout_ms: int = 3000,
    cache_ttl_seconds: float = DOCKER_PROBE_CACHE_TTL_SECONDS,
) -> tuple[bool, str | None]:
    """Return whether Docker CLI is available for sandbox execution."""
    cache_key = "default" if runner is None else f"runner:{id(runner)}"
    now = time.monotonic()
    cached = _docker_probe_cache.get(cache_key)
    if cached and cache_ttl_seconds > 0:
        cached_at, value = cached
        if now - cached_at <= cache_ttl_seconds:
            return value

    backend = runner or LocalSubprocessBackend()
    try:
        result = await backend.run("docker --version", cwd=None, timeout_ms=timeout_ms)
    except Exception as exc:
        value = (False, f"docker probe failed: {exc}")
        _docker_probe_cache[cache_key] = (now, value)
        return value
    if result.timed_out:
        value = (False, f"docker probe timed out after {result.timeout_ms}ms")
        _docker_probe_cache[cache_key] = (now, value)
        return value
    if result.error:
        value = (False, result.error)
        _docker_probe_cache[cache_key] = (now, value)
        return value
    if result.exit_code != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.exit_code}"
        value = (False, f"docker unavailable: {detail}")
        _docker_probe_cache[cache_key] = (now, value)
        return value
    value = (True, None)
    _docker_probe_cache[cache_key] = (now, value)
    return value


async def assess_sandbox_readiness(cfg: object) -> SandboxReadiness:
    """Assess whether the configured Bash backend is production-ready."""
    backend = str(getattr(cfg, "bash_backend", "local") or "local").lower()
    if backend == "local":
        return SandboxReadiness(
            backend="local",
            status="degraded",
            reasons=("local backend is not an isolation boundary",),
        )
    if backend == "restricted":
        reasons = ["restricted backend enforces command policy but still runs on host"]
        if bool(getattr(cfg, "bash_sandbox_use_temp_workdir", True)):
            reasons.append("temporary working directory enabled")
        return SandboxReadiness(
            backend="restricted",
            status="degraded",
            reasons=tuple(reasons),
        )
    if backend == "docker":
        available, error = await probe_docker_available()
        reasons: list[str] = []
        if not available:
            reasons.append(error or "docker CLI unavailable")
        network = str(getattr(cfg, "bash_docker_network", "none") or "none")
        if network != "none":
            reasons.append(f"network is not disabled: {network}")
        if not getattr(cfg, "bash_docker_memory", None):
            reasons.append("memory limit not configured")
        if not getattr(cfg, "bash_docker_cpus", None):
            reasons.append("CPU limit not configured")
        default_hardening = DockerSandboxConfig().extra_args
        hardened = all(arg in default_hardening for arg in ("--read-only", "--cap-drop", "ALL", "no-new-privileges"))
        status = "ready" if available and not reasons else ("degraded" if available else "unavailable")
        return SandboxReadiness(
            backend="docker",
            status=status,
            reasons=tuple(reasons),
            docker_available=available,
            docker_error=error,
            image=str(getattr(cfg, "bash_docker_image", "python:3.12-slim") or "python:3.12-slim"),
            network=network,
            memory=getattr(cfg, "bash_docker_memory", None) or None,
            cpus=getattr(cfg, "bash_docker_cpus", None) or None,
            hardened=hardened,
        )
    return SandboxReadiness(
        backend=backend,
        status="unavailable",
        reasons=(f"unknown bash backend: {backend}",),
    )


def clear_docker_probe_cache() -> None:
    """Clear cached Docker probe results (primarily for tests)."""
    _docker_probe_cache.clear()


def build_docker_run_command(
    command: str,
    *,
    cwd: str | None,
    config: DockerSandboxConfig | None = None,
) -> str:
    """Build a `docker run` shell command for executing Bash inside a container."""
    cfg = config or DockerSandboxConfig()
    parts = ["docker", "run", "--rm", "--network", cfg.network]
    if cfg.memory:
        parts.extend(["--memory", cfg.memory])
    if cfg.cpus:
        parts.extend(["--cpus", cfg.cpus])
    if cwd:
        parts.extend(["-v", f"{os.path.abspath(cwd)}:{cfg.workdir}", "-w", cfg.workdir])
    parts.extend(cfg.extra_args)
    parts.extend([cfg.image, "sh", "-lc", command])
    return " ".join(_shell_quote(part) for part in parts)


def create_bash_backend_from_config(cfg: object) -> BashExecutionBackend | None:
    """Create an optional Bash execution backend from CCConfig-like objects."""
    backend = str(getattr(cfg, "bash_backend", "local") or "local").lower()
    if backend == "local":
        return None

    policy = RestrictedBashPolicy(
        allowed_commands=tuple(getattr(cfg, "bash_sandbox_allowed_commands", ()) or ()),
        denied_commands=tuple(getattr(cfg, "bash_sandbox_denied_commands", ()) or ()),
        max_timeout_ms=int(getattr(cfg, "bash_sandbox_max_timeout_ms", DEFAULT_TIMEOUT_MS)),
        use_temp_workdir=bool(getattr(cfg, "bash_sandbox_use_temp_workdir", True)),
        inherit_cwd_when_provided=bool(getattr(cfg, "bash_sandbox_inherit_cwd", False)),
        scrub_proxy_env=bool(getattr(cfg, "bash_sandbox_scrub_proxy_env", True)),
    )
    if backend == "restricted":
        return RestrictedSubprocessBackend(policy)
    if backend == "docker":
        return DockerSandboxBackend(DockerSandboxConfig(
            image=str(getattr(cfg, "bash_docker_image", "python:3.12-slim") or "python:3.12-slim"),
            network=str(getattr(cfg, "bash_docker_network", "none") or "none"),
            memory=getattr(cfg, "bash_docker_memory", None) or None,
            cpus=getattr(cfg, "bash_docker_cpus", None) or None,
            policy=policy,
        ))
    raise ValueError(f"unknown bash backend: {backend}")


def clamp_timeout_ms(timeout: object) -> int:
    """Clamp caller-provided timeout to the supported range."""
    if timeout is None:
        return DEFAULT_TIMEOUT_MS
    try:
        timeout_ms = int(timeout)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_MS
    return min(max(timeout_ms, 1), MAX_TIMEOUT_MS)


def _first_command_word(command: str) -> str:
    try:
        parts = shlex.split(command, posix=sys.platform != "win32")
    except ValueError:
        parts = command.split()
    if not parts:
        return ""
    executable = parts[0].strip("\"'")
    return os.path.basename(executable).lower()


def _shell_quote(value: str) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline([value])
    return shlex.quote(value)


def _scrubbed_env() -> dict[str, str]:
    blocked_keys = {
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    }
    return {
        key: value
        for key, value in os.environ.items()
        if key.lower() not in blocked_keys
    }


def render_bash_result(
    result: BashExecutionResult,
    *,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> tuple[str, bool]:
    """Convert a backend result into tool-facing text and error state."""
    if result.timed_out:
        return f"Command timed out after {result.timeout_ms}ms", True
    if result.error:
        return f"Error executing command: {result.error}", True

    output = result.stdout
    if result.stderr:
        output = f"{result.stdout}\n{result.stderr}" if result.stdout else result.stderr

    if len(output.encode("utf-8")) > max_output_bytes:
        output, _ = externalize_text_if_large(
            output,
            threshold_bytes=max_output_bytes,
            preview_chars=max_output_bytes // 4,
        )

    if result.exit_code != 0:
        output = (
            f"{output}\n\nExit code: {result.exit_code}"
            if output
            else f"Exit code: {result.exit_code}"
        )

    return output or "(no output)", result.exit_code != 0


async def run_bash_command(
    command: str,
    *,
    cwd: str | None,
    timeout_ms: int,
    backend: BashExecutionBackend | None = None,
) -> tuple[str, bool]:
    """Run a command through the configured backend and render its result."""
    runner = backend or LocalSubprocessBackend()
    try:
        result = await runner.run(command, cwd=cwd, timeout_ms=timeout_ms)
    except Exception as exc:
        result = BashExecutionResult(error=str(exc), timeout_ms=timeout_ms)
    return render_bash_result(result)


async def run_bash_command_with_result(
    command: str,
    *,
    cwd: str | None,
    timeout_ms: int,
    backend: BashExecutionBackend | None = None,
) -> tuple[str, bool, BashExecutionResult]:
    """Run a command and return both rendered output and the raw backend result."""
    runner = backend or LocalSubprocessBackend()
    try:
        result = await runner.run(command, cwd=cwd, timeout_ms=timeout_ms)
    except Exception as exc:
        result = BashExecutionResult(error=str(exc), timeout_ms=timeout_ms)
    content, is_error = render_bash_result(result)
    return content, is_error, result


def serialize_bash_sandbox_decision(
    decision: BashSandboxDecision | None,
) -> dict[str, Any] | None:
    """Convert sandbox decision metadata into JSON-safe audit/span data."""
    if decision is None:
        return None
    return {
        "backend": decision.backend,
        "allowed": decision.allowed,
        "reason": decision.reason,
        "effective_cwd": decision.effective_cwd,
        "timeout_ms": decision.timeout_ms,
    }
