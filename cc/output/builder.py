"""Build structured final output from runtime messages and audit data."""

from __future__ import annotations

from typing import Any

from cc.output.schema import FinalOutput, OutputArtifactRef, RunSummary


def build_final_output(
    messages: list[Any] | None = None,
    *,
    audit_trace: Any | None = None,
    usage: Any | None = None,
) -> FinalOutput:
    """Build a structured final output for a completed turn.

    The builder accepts LangChain messages, internal message records, or plain
    dictionaries so it can be reused by stream, tests, and audit replay paths.
    """
    messages = messages or []
    answer = _last_assistant_text(messages)
    tool_calls = _collect_tool_calls(audit_trace)
    artifacts = _collect_artifacts(tool_calls)
    sandbox_violations = _count_sandbox_violations(tool_calls)
    tool_error_count = sum(1 for call in tool_calls if bool(call.get("error") or call.get("is_error")))

    input_tokens = _usage_value(usage, "input_tokens")
    output_tokens = _usage_value(usage, "output_tokens")
    if not input_tokens and not output_tokens and audit_trace is not None:
        for entry in getattr(audit_trace, "entries", []) or []:
            token_usage = getattr(entry, "token_usage", {}) or {}
            input_tokens += int(token_usage.get("input_tokens", 0) or 0)
            output_tokens += int(token_usage.get("output_tokens", 0) or 0)

    warnings: list[str] = []
    if sandbox_violations:
        warnings.append(f"{sandbox_violations} sandbox violation(s) recorded")
    if tool_error_count:
        warnings.append(f"{tool_error_count} tool error(s) recorded")

    risk_level = "low"
    if sandbox_violations:
        risk_level = "high"
    elif tool_error_count or warnings:
        risk_level = "medium"

    summary = RunSummary(
        tool_call_count=len(tool_calls),
        tool_error_count=tool_error_count,
        sandbox_violation_count=sandbox_violations,
        artifact_count=len(artifacts),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    audit_refs: list[str] = []
    execution_id = getattr(audit_trace, "execution_id", "") if audit_trace is not None else ""
    if execution_id:
        audit_refs.append(str(execution_id))

    return FinalOutput(
        answer=answer,
        summary=summary,
        risk_level=risk_level,  # type: ignore[arg-type]
        warnings=warnings,
        artifacts=artifacts,
        audit_refs=audit_refs,
    )


def _last_assistant_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        role = _message_role(message)
        if role not in {"assistant", "ai", "AIMessage"}:
            continue
        return _content_to_text(_message_content(message)).strip()
    return ""


def _message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or message.get("type") or "")
    role = getattr(message, "role", "")
    if role:
        return str(role)
    return type(message).__name__


def _message_content(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("content", "")
    return getattr(message, "content", "")


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    chunks.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
        return "".join(chunks)
    return str(content)


def _collect_tool_calls(audit_trace: Any | None) -> list[dict[str, Any]]:
    if audit_trace is None:
        return []
    calls: list[dict[str, Any]] = []
    for entry in getattr(audit_trace, "entries", []) or []:
        for call in getattr(entry, "tool_calls", []) or []:
            if isinstance(call, dict):
                calls.append(call)
    return calls


def _collect_artifacts(tool_calls: list[dict[str, Any]]) -> list[OutputArtifactRef]:
    artifacts: list[OutputArtifactRef] = []
    seen: set[str] = set()
    for call in tool_calls:
        artifact = call.get("artifact")
        if not isinstance(artifact, dict):
            continue
        uri = str(artifact.get("uri", ""))
        if not uri or uri in seen:
            continue
        seen.add(uri)
        artifacts.append(OutputArtifactRef.from_dict(artifact))
    return artifacts


def _count_sandbox_violations(tool_calls: list[dict[str, Any]]) -> int:
    count = 0
    for call in tool_calls:
        sandbox = call.get("sandbox")
        if isinstance(sandbox, dict) and sandbox.get("allowed") is False:
            count += 1
    return count


def _usage_value(usage: Any | None, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key, 0) or 0)
    return int(getattr(usage, key, 0) or 0)
