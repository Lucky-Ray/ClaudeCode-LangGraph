from __future__ import annotations

import json

from cc.self_improve.experience import ExperienceLesson, ExperienceStore
from cc.scheduler.heartbeat import run_heartbeat_tick


async def test_heartbeat_consolidates_duplicate_lessons(tmp_path) -> None:
    store = ExperienceStore(tmp_path)
    lesson = ExperienceLesson(
        trigger="same trigger",
        problem="p1",
        successful_pattern="do x",
        scope="/proj",
        confidence=0.6,
    )
    duplicate = ExperienceLesson(
        trigger="same trigger",
        problem="p2",
        successful_pattern="do x",
        scope="/proj",
        confidence=0.9,
    )
    with store._path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(lesson.to_dict(), ensure_ascii=False) + "\n")
        f.write(json.dumps(duplicate.to_dict(), ensure_ascii=False) + "\n")

    result = await run_heartbeat_tick(scope="/proj", store=store)

    remaining = await store.list_lessons(scope="/proj", limit=10)
    assert result.consolidated_duplicates == 1
    assert len(remaining) == 1
    assert remaining[0].confidence == 0.9
