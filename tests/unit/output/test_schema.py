"""Tests for structured final output schema."""

from __future__ import annotations


def test_empty_final_output_roundtrip() -> None:
    from cc.output.schema import FinalOutput

    output = FinalOutput()
    restored = FinalOutput.from_json(output.to_json())

    assert restored is not None
    assert restored.answer == ""
    assert restored.summary.tool_call_count == 0
    assert restored.schema_version == "final_output.v1"


def test_artifacts_and_action_items_roundtrip() -> None:
    from cc.output.schema import FinalOutput, OutputActionItem, OutputArtifactRef

    output = FinalOutput(
        answer="done",
        action_items=[OutputActionItem(title="Review diff", priority="high")],
        artifacts=[OutputArtifactRef(uri="artifact://abc", artifact_id="abc", size_bytes=12)],
    )
    restored = FinalOutput.from_dict(output.to_dict())

    assert restored is not None
    assert restored.action_items[0].title == "Review diff"
    assert restored.action_items[0].priority == "high"
    assert restored.artifacts[0].uri == "artifact://abc"
    assert restored.artifacts[0].size_bytes == 12
