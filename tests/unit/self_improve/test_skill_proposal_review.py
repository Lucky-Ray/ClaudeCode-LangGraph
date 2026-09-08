from __future__ import annotations

from cc.self_improve.experience import (
    ExperienceLesson,
    SkillProposalStore,
    approve_skill_proposal,
    create_skill_proposal_for_lesson,
    reject_skill_proposal,
)
from cc.skills.loader import load_skills


async def test_approve_and_reject_skill_proposal(tmp_path) -> None:
    lesson = ExperienceLesson(
        trigger="self-evolution retrieve lessons",
        problem="wrong direction",
        successful_pattern="persist and retrieve experience lessons",
        scope="/proj",
        confidence=0.8,
    )
    lesson_store_dir = tmp_path / "lessons"
    proposal_store = SkillProposalStore(tmp_path / "proposals")
    from cc.self_improve.experience import ExperienceStore
    lesson_store = ExperienceStore(lesson_store_dir)
    await lesson_store.save(lesson)
    proposal = await create_skill_proposal_for_lesson(
        lesson.lesson_id,
        lesson_store=lesson_store,
        proposal_store=proposal_store,
    )
    assert proposal is not None

    rejected = await reject_skill_proposal(proposal.proposal_id, proposal_store=proposal_store)
    assert rejected.status == "rejected"

    proposal2 = await create_skill_proposal_for_lesson(
        lesson.lesson_id,
        lesson_store=lesson_store,
        proposal_store=proposal_store,
    )
    assert proposal2 is not None
    approved, path = await approve_skill_proposal(
        proposal2.proposal_id,
        proposal_store=proposal_store,
        skills_dir=tmp_path / "skills",
    )
    assert approved.status == "approved"
    assert path is not None
    skill_path = tmp_path / "skills" / "self-evolution-retrieve-lessons" / "SKILL.md"
    assert path == str(skill_path)
    assert skill_path.is_file()
    assert (tmp_path / "proposals" / "approved" / proposal2.proposal_id / "PROPOSAL.md").is_file()
    assert not (tmp_path / "proposals" / "proposals.jsonl").exists()
    loaded = load_skills(str(tmp_path), claude_dir=tmp_path)
    assert [skill.name for skill in loaded] == ["self-evolution-retrieve-lessons"]
