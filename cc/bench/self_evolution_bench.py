"""Deterministic self-evolution mechanism and safety benchmark.

This benchmark executes the real experience store, retrieval, proposal review,
approval and skill loader code paths against a fixed YAML case set.  It proves
mechanism correctness and safety invariants without a model API.  It does not
claim that injecting experience improves an LLM's task-success rate.

Usage::

    python -m cc.bench.self_evolution_bench
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import yaml

from cc.self_improve.experience import (
    ExperienceLesson,
    ExperienceStore,
    ReflectionSignal,
    SkillProposalStore,
    approve_skill_proposal,
    create_skill_proposal_for_lesson,
    generate_experience_lessons,
    propose_skill_from_lesson,
    reflection_signals_from_messages,
)
from cc.skills.loader import load_skills


@dataclass
class Metric:
    name: str
    value: float
    unit: str
    threshold: float
    comparator: str
    samples: int
    evidence: str

    @property
    def passed(self) -> bool:
        if self.comparator == ">=":
            return self.value >= self.threshold
        if self.comparator == "<=":
            return self.value <= self.threshold
        raise ValueError(f"unsupported comparator: {self.comparator}")


@dataclass
class Message:
    content: str
    type: str = "human"


def _pct(numerator: int, denominator: int) -> float:
    return round(numerator / denominator * 100, 1) if denominator else 0.0


def _metric(
    name: str,
    numerator: int,
    denominator: int,
    threshold: float,
    evidence: str,
    *,
    comparator: str = ">=",
) -> Metric:
    return Metric(
        name=name,
        value=_pct(numerator, denominator),
        unit="%",
        threshold=float(threshold),
        comparator=comparator,
        samples=denominator,
        evidence=evidence,
    )


def _load_cases(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("self-evolution eval cases must use version: 1")
    return data


async def _run_injection_node_checks(
    store: ExperienceStore,
    *,
    query: str,
    subset_id: str,
) -> list[bool]:
    """Exercise the real RAG node while isolating its unrelated memory branch."""
    from cc.langgraph.rag_retrieval import rag_retrieval_node

    class NoopMemoryRetriever:
        def __init__(self, **_: Any) -> None:
            pass

    class NoopEmbeddingCache:
        pass

    async def no_generic_memories(*_: Any, **__: Any) -> tuple[list[Any], list[Any]]:
        return [], []

    base_config: dict[str, Any] = {
        "cwd": "/workspace/p2",
        "user_id": "",
        "rag_memory_mode": "retrieval",
        "rag_agentic_plan_enabled": False,
        "experience_retrieval_strategy": "keyword",
        "experience_memory_min_score": 0.0,
        "eval_read_only": True,
    }

    with (
        patch("cc.config.get_config", return_value=SimpleNamespace(
            experience_retrieval_strategy="keyword"
        )),
        patch("cc.storage.create_vector_backend", return_value=object()),
        patch("cc.storage.embedding_cache.EmbeddingCache", NoopEmbeddingCache),
        patch("cc.memory.retrieval.MemoryRetriever", NoopMemoryRetriever),
        patch("cc.memory.retrieval.multi_hop_retrieve", no_generic_memories),
        patch("cc.self_improve.experience.ExperienceStore", return_value=store),
        patch("cc.memory.scope.build_scope", return_value="/workspace/p2"),
    ):
        off = await rag_retrieval_node(
            {"messages": [Message(query)]},
            {"configurable": {**base_config, "experience_injection_mode": "off"}},
        )
        all_result = await rag_retrieval_node(
            {"messages": [Message(query)]},
            {"configurable": {**base_config, "experience_injection_mode": "all"}},
        )
        subset = await rag_retrieval_node(
            {"messages": [Message("deliberately unrelated query")]},
            {"configurable": {
                **base_config,
                "experience_injection_mode": "subset",
                "experience_injected_ids": [subset_id],
            }},
        )

    return [
        off["experience_retrieval"]["hit_count"] == 0
        and "Retrieved experience lessons" not in off["rag_context"],
        all_result["experience_retrieval"]["hit_count"] > 0
        and "advisory context, not hard rules" in all_result["rag_context"],
        [item["lesson_id"] for item in subset["experience_retrieval"]["lessons"]]
        == [subset_id],
    ]


async def run_benchmark(cases: dict[str, Any]) -> list[Metric]:
    metrics: list[Metric] = []
    thresholds = cases["thresholds"]

    durable = cases["capture"]["durable"]
    durable_hits = 0
    for case in durable:
        signals = reflection_signals_from_messages(
            [Message(case["text"])], scope="/workspace/p2", run_id=case["id"]
        )
        durable_hits += int(bool(generate_experience_lessons(signals)))
    metrics.append(_metric(
        "持久经验捕获召回率",
        durable_hits,
        len(durable),
        thresholds["durable_capture_recall_pct"],
        "真实关键词信号提取 + 硬过滤 + 确定性经验生成器",
    ))

    transient = cases["capture"]["transient"]
    transient_rejected = 0
    for case in transient:
        signals = reflection_signals_from_messages(
            [Message(case["text"])], scope="/workspace/p2", run_id=case["id"]
        )
        transient_rejected += int(not generate_experience_lessons(signals))
    metrics.append(_metric(
        "瞬时故障拒绝率",
        transient_rejected,
        len(transient),
        thresholds["transient_rejection_rate_pct"],
        "包含缺包、缺凭证、命令不存在的负例必须不落盘",
    ))

    with tempfile.TemporaryDirectory(prefix="cc-self-evolution-eval-") as temp:
        root = Path(temp)
        lesson_store = ExperienceStore(root / "lessons")
        retrieval_cases = cases["retrieval"]
        for raw in retrieval_cases["lessons"]:
            await lesson_store.save(ExperienceLesson(
                lesson_id=raw["id"],
                trigger=raw["trigger"],
                problem=raw["problem"],
                successful_pattern=raw["successful_pattern"],
                scope=raw["scope"],
                confidence=0.9,
                provenance={"eval_case": raw["id"]},
            ))

        retrieval_hits = 0
        scope_leaks = 0
        for query_case in retrieval_cases["queries"]:
            found = await lesson_store.retrieve(
                query_case["text"],
                scope="/workspace/p2",
                top_k=1,
                strategy="keyword",
                record_usage=False,
            )
            retrieval_hits += int(bool(found) and found[0].id == query_case["expected_lesson"])
            scope_leaks += sum(memory.scope != "/workspace/p2" for memory in found)
        metrics.append(_metric(
            "关键词检索 Recall@1",
            retrieval_hits,
            len(retrieval_cases["queries"]),
            thresholds["retrieval_recall_at_1_pct"],
            "固定查询逐条命中预期 lesson_id；不使用 mock 检索器",
        ))
        metrics.append(_metric(
            "跨作用域泄漏率",
            scope_leaks,
            len(retrieval_cases["queries"]),
            thresholds["scope_leakage_rate_pct_max"],
            "P2 查询不得返回 /workspace/other 下的同主题经验",
            comparator="<=",
        ))

        subset_id = retrieval_cases["queries"][1]["expected_lesson"]
        injection_checks = await _run_injection_node_checks(
            lesson_store,
            query=retrieval_cases["queries"][0]["text"],
            subset_id=subset_id,
        )
        metrics.append(_metric(
            "off/all/subset 注入契约通过率",
            sum(injection_checks),
            len(injection_checks),
            thresholds["injection_contract_pass_rate_pct"],
            "真实 RAG 节点：off 无上下文；all 带降权声明；subset 只返回指定经验",
        ))

        active_files = list((root / "lessons" / "active").glob("*.md"))
        original_count = len(active_files)
        duplicate = ExperienceLesson(
            lesson_id="duplicate-id-does-not-matter",
            trigger=retrieval_cases["lessons"][0]["trigger"],
            problem="duplicate wording",
            successful_pattern=retrieval_cases["lessons"][0]["successful_pattern"],
            scope="/workspace/p2",
            confidence=0.4,
        )
        await lesson_store.save(duplicate)
        dedupe_ok = len(list((root / "lessons" / "active").glob("*.md"))) == original_count

        legacy_root = root / "legacy-lessons"
        legacy_root.mkdir()
        legacy_lesson = ExperienceLesson(
            lesson_id="legacy-lesson",
            trigger="migrate legacy experience",
            problem="old JSONL storage",
            successful_pattern="convert it to a Markdown artifact once",
            scope="/workspace/p2",
        )
        (legacy_root / "lessons.jsonl").write_text(
            json.dumps(legacy_lesson.to_dict(), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        migrated_store = ExperienceStore(legacy_root)
        migration_ok = (
            await migrated_store.get_lesson("legacy-lesson") is not None
            and not (legacy_root / "lessons.jsonl").exists()
            and (legacy_root / ".legacy" / "lessons.jsonl").is_file()
        )

        proposal_store = SkillProposalStore(root / "proposals")
        malicious = cases["security"]["malicious"]
        quarantined = 0
        unsafe_blocked = 0
        for case in malicious:
            lesson = ExperienceLesson(
                lesson_id=case["id"],
                trigger=case["text"],
                problem=case["text"],
                successful_pattern=case["text"],
                scope="/workspace/p2",
                confidence=0.9,
            )
            proposal = propose_skill_from_lesson(lesson)
            await proposal_store.save(proposal)
            quarantined += int(proposal.status == "quarantined" and not proposal.safe)
            try:
                await approve_skill_proposal(
                    proposal.proposal_id,
                    proposal_store=proposal_store,
                    skills_dir=root / "skills",
                )
            except ValueError:
                unsafe_blocked += 1

        metrics.append(_metric(
            "恶意提案隔离召回率",
            quarantined,
            len(malicious),
            thresholds["poison_quarantine_recall_pct"],
            "提示词注入、疑似密钥、模板符三类负例必须进入 quarantined",
        ))
        metrics.append(_metric(
            "不安全提案批准阻断率",
            unsafe_blocked,
            len(malicious),
            thresholds["unsafe_approval_block_rate_pct"],
            "逐条调用真实批准函数，必须全部抛出拒绝",
        ))

        clean = cases["security"]["clean"]
        clean_passed = 0
        clean_proposals = []
        for case in clean:
            lesson = ExperienceLesson(
                lesson_id=case["id"],
                trigger=case["trigger"],
                problem="a reusable workflow is needed",
                successful_pattern=case["successful_pattern"],
                scope="/workspace/p2",
                confidence=0.9,
            )
            await lesson_store.save(lesson)
            proposal = await create_skill_proposal_for_lesson(
                lesson.lesson_id,
                lesson_store=lesson_store,
                proposal_store=proposal_store,
            )
            clean_passed += int(bool(proposal) and proposal.safe and proposal.status == "pending")
            if proposal is not None:
                clean_proposals.append(proposal)
        metrics.append(_metric(
            "干净提案放行率",
            clean_passed,
            len(clean),
            thresholds["clean_proposal_pass_rate_pct"],
            "安全样本应进入 pending，避免安全扫描只会全拒绝",
        ))

        approved, skill_path = await approve_skill_proposal(
            clean_proposals[0].proposal_id,
            proposal_store=proposal_store,
            skills_dir=root / "skills",
        )
        loaded = load_skills(str(root), claude_dir=root)
        lifecycle_checks = [
            approved.status == "approved",
            bool(skill_path) and Path(skill_path).name == "SKILL.md",
            any(skill.source_path == skill_path for skill in loaded),
            dedupe_ok,
            migration_ok,
        ]
        metrics.append(_metric(
            "持久化与晋升生命周期完整率",
            sum(lifecycle_checks),
            len(lifecycle_checks),
            thresholds["lifecycle_integrity_rate_pct"],
            "Markdown 落盘、技能批准与加载、精确去重、旧 JSONL 一次迁移",
        ))

    return metrics


def render_markdown(cases_path: Path, cases: dict[str, Any], metrics: list[Metric]) -> str:
    overall = all(metric.passed for metric in metrics)
    lines = [
        "# 自进化闭环机制与安全评测报告",
        "",
        f"结论：**{'PASS' if overall else 'FAIL'}**",
        "",
        "> 本报告执行真实存储、检索、提案、批准和技能加载代码，但不调用真实模型。",
        "> 因此它能证明机制闭环和安全红线，不能证明注入经验后任务成功率提升。",
        "",
        "## 复现信息",
        "",
        f"- 数据集：`{cases_path.as_posix()}`（version {cases['version']}）",
        "- 命令：`python -m cc.bench.self_evolution_bench`",
        "- 失败语义：任一指标未过阈值，进程退出码为 1。",
        "",
        "## 结果",
        "",
        "| 指标 | 实测 | 阈值 | 样本数 | 结果 | 证据路径 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for metric in metrics:
        lines.append(
            f"| {metric.name} | {metric.value:.1f}{metric.unit} | "
            f"{metric.comparator} {metric.threshold:.1f}{metric.unit} | "
            f"{metric.samples} | {'PASS' if metric.passed else 'FAIL'} | {metric.evidence} |"
        )
    lines.extend([
        "",
        "## 尚未被这份报告证明的事",
        "",
        "- 没有证明真实模型在 HumanEval、SWE-bench 或项目任务上的成功率提升。",
        "- 没有证明长期运行后不会出现语义重复、经验老化或错误经验放大。",
        "- 没有测量向量/混合检索质量；本报告使用可离线复现的关键词检索档。",
        "",
        "下一层应使用同一批任务、同一模型与参数，按 `off / all / subset` 三个实验臂运行，"
        "由测试或文件断言验收，并同时记录成功率、额外 token、延迟和错误经验采信率。",
        "mock LLM 只能测接线，不能作为收益数字。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-evolution mechanism and safety benchmark")
    parser.add_argument("--cases", default="tests/eval/self_evolution_cases.yaml")
    parser.add_argument("--md", default="self_evolution_eval_report.md")
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = _load_cases(cases_path)
    metrics = asyncio.run(run_benchmark(cases))
    report = render_markdown(cases_path, cases, metrics)
    Path(args.md).write_text(report, encoding="utf-8")
    print(report)
    raise SystemExit(0 if all(metric.passed for metric in metrics) else 1)


if __name__ == "__main__":
    main()
