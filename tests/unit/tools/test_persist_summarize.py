from __future__ import annotations

from cc.tools.artifacts import _middle_out_preview, externalize_text_if_large


def test_middle_out_preview_keeps_head_and_tail() -> None:
    content = "A" * 100 + "MIDDLE" + "B" * 100
    preview = _middle_out_preview(content, 80)
    assert preview.startswith("A")
    assert preview.endswith("B")
    assert "omitted" in preview


def test_externalize_uses_middle_out_preview(tmp_path) -> None:
    content = "x" * 5000
    rendered, artifact = externalize_text_if_large(
        content,
        threshold_bytes=100,
        base_dir=tmp_path,
    )
    assert artifact is not None
    assert "ArtifactRead" in rendered
    assert "omitted" in rendered
