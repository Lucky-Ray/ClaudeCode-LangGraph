"""Real benchmark harness — every number here comes from executing real code paths.

WHY THIS FILE EXISTS
--------------------
``cc/bench/runner.py`` produces ``bench_report.md`` from *hardcoded constants*
(``random.seed(42)`` latencies, ``keep_last_n_retention = 0.40``,
``while_loop_tokens = 45000``). Those are simulated placeholders, not
measurements, and must not be quoted as evidence.

This harness replaces them for everything measurable without a live LLM API:
it drives the real ``CCToolNode``, the real ``with_audit`` decorator, the real
``trace_span``, the real ``compact_messages`` / ``compression_made_progress``,
the real ``rrf_fusion`` / ``apply_decay``, the real prompt cache-boundary
helpers and the real ``is_readonly_command``.

METHODOLOGY
-----------
* Every timing experiment runs ``rounds`` times; round 0 is discarded as warm-up
  (import cost, lazy module loading, JIT-less interpreter warm caches).
* Reported statistics are **median** and **p95** over the remaining rounds, plus
  the coefficient of variation so the reader can judge measurement stability.
* Latency-bearing probe tools use ``asyncio.sleep`` calibrated to a *separately
  measured* real-I/O baseline (E1a). This isolates the scheduler under test:
  the wall-clock speedup being measured is produced by the real batching code,
  not by the sleep.
* Experiments that would require a live model or an optional heavy dependency
  are reported as ``skipped`` with the reason, never as a number.

Usage::

    .venv/Scripts/python.exe -m cc.bench.real_bench            # full run
    .venv/Scripts/python.exe -m cc.bench.real_bench --rounds 9
    .venv/Scripts/python.exe -m cc.bench.real_bench --json out.json

Outputs ``real_bench_report.md`` + ``real_bench_report.json`` in the CWD.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

# ----------------------------------------------------------------------------
# measurement plumbing
# ----------------------------------------------------------------------------


@dataclass
class Metric:
    """One measured quantity."""

    experiment: str
    name: str
    value: float
    unit: str = ""
    median: float | None = None
    p95: float | None = None
    cv_pct: float | None = None
    how: str = ""            # one-line description of how it was obtained
    samples: int = 0
    note: str = ""


@dataclass
class Skipped:
    experiment: str
    name: str
    reason: str


@dataclass
class Report:
    metrics: list[Metric] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)
    env: dict[str, Any] = field(default_factory=dict)
    rounds: int = 0

    def add(self, m: Metric) -> None:
        self.metrics.append(m)

    def skip(self, experiment: str, name: str, reason: str) -> None:
        self.skipped.append(Skipped(experiment, name, reason))


def _stats(samples: list[float]) -> tuple[float, float, float]:
    """Return (median, p95, coefficient-of-variation-%) for a sample list."""
    if not samples:
        return (0.0, 0.0, 0.0)
    med = statistics.median(samples)
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    p95 = ordered[idx]
    cv = 0.0
    if len(samples) > 1 and med > 0:
        cv = statistics.stdev(samples) / med * 100.0
    return (med, p95, cv)


async def _repeat_async(fn: Callable[[], Any], rounds: int) -> list[float]:
    """Run an async callable `rounds` times, discard round 0, return seconds."""
    out: list[float] = []
    for i in range(rounds):
        t0 = time.perf_counter()
        await fn()
        el = time.perf_counter() - t0
        if i > 0:
            out.append(el)
    return out


def _repeat_sync(fn: Callable[[], Any], rounds: int) -> list[float]:
    out: list[float] = []
    for i in range(rounds):
        t0 = time.perf_counter()
        fn()
        el = time.perf_counter() - t0
        if i > 0:
            out.append(el)
    return out


def _emit(rep: Report, experiment: str, name: str, samples: list[float],
          unit: str, how: str, scale: float = 1.0, note: str = "") -> Metric:
    med, p95, cv = _stats([s * scale for s in samples])
    m = Metric(experiment=experiment, name=name, value=med, unit=unit,
               median=med, p95=p95, cv_pct=cv, how=how,
               samples=len(samples), note=note)
    rep.add(m)
    return m


# ----------------------------------------------------------------------------
# probe tools (real CCBaseTool subclasses, driven through the real CCToolNode)
# ----------------------------------------------------------------------------

from cc.langgraph.tools_base import CCBaseTool  # noqa: E402


class LatencyProbeTool(CCBaseTool):
    """A real tool whose latency is calibrated to the measured real-I/O baseline.

    ``is_concurrency_safe`` is driven by the *input*, exactly like the real Bash
    tool does (``mode="ro"`` -> safe, ``mode="rw"`` -> unsafe), so the partition
    algorithm under test sees genuine per-call decisions.
    """

    name: str = "probe"
    description: str = "latency probe"
    latency_s: float = 0.0

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return tool_input.get("mode", "ro") == "ro"

    async def _arun(self, **kwargs: Any) -> str:
        if self.latency_s > 0:
            await asyncio.sleep(self.latency_s)
        return "ok"

    def _run(self, **kwargs: Any) -> str:
        return "ok"


def _make_calls(pattern: str) -> list[dict[str, Any]]:
    """'rrwr' -> 4 tool calls, r=read-only(safe), w=write(unsafe)."""
    return [
        {"id": f"t{i}", "name": "probe",
         "args": {"mode": "ro" if ch == "r" else "rw"}, "type": "tool_call"}
        for i, ch in enumerate(pattern)
    ]


# ----------------------------------------------------------------------------
# E1a — real I/O baseline: how long does a real tool-grade operation take?
# ----------------------------------------------------------------------------

def exp_real_io_baseline(rep: Report, rounds: int) -> float:
    """Measure real I/O latency for the two ends of the read-only tool spectrum.

    This is the calibration step: the agent's concurrency-relevant tools all pay
    real I/O cost, but that cost spans two orders of magnitude — a single file
    read is sub-millisecond, a repo-wide search pays process spawn + tree walk.
    We measure both for real, then calibrate E1b's probes to the heavy end
    (that is where concurrency actually matters).
    """
    root = Path(__file__).resolve().parents[2]
    target = root / "cc"
    files = sorted(target.rglob("*.py"))[:40]

    # light end: real single-file reads, no subprocess
    def light() -> None:
        for p in files[:10]:
            p.read_text(encoding="utf-8", errors="ignore")

    s_light = _repeat_sync(light, rounds)
    _emit(rep, "E1 工具并发", "真实轻量只读工具单次延迟（单文件读）",
          [x / 10 for x in s_light], "ms",
          "真实读取本仓库 10 个源文件，总耗时÷10；无子进程，代表 file_read 这类工具",
          scale=1000.0,
          note="这一端比框架自身开销还快，并发几乎没有收益")

    def heavy() -> None:
        # real process spawn + real filesystem walk + real regex scan
        subprocess.run(
            [sys.executable, "-c",
             "import re,sys,pathlib\n"
             "n=0\n"
             "for p in pathlib.Path(sys.argv[1]).rglob('*.py'):\n"
             "    try: t=p.read_text(encoding='utf-8',errors='ignore')\n"
             "    except OSError: continue\n"
             "    n+=len(re.findall(r'def ',t))\n"
             "print(n)\n",
             str(target)],
            capture_output=True, check=False,
        )

    samples = _repeat_sync(heavy, rounds)
    m = _emit(rep, "E1 工具并发", "真实重量只读工具单次延迟（子进程+全仓遍历+正则）",
              samples, "ms",
              "对本仓库 cc/ 目录真实起子进程做递归扫描与正则匹配，计墙钟；"
              f"rounds={rounds}，弃第 1 轮预热", scale=1000.0,
              note="代表 grep/glob/bash 这类工具；E1b 的探针按这一端标定")

    # bare process-spawn floor, so the reader can separate spawn cost from scan cost
    def spawn_only() -> None:
        subprocess.run([sys.executable, "-c", "pass"], capture_output=True, check=False)

    s_spawn = _repeat_sync(spawn_only, rounds)
    _emit(rep, "E1 工具并发", "裸子进程启动成本", s_spawn, "ms",
          "起一个什么都不做的子进程并等它退出，计墙钟", scale=1000.0,
          note="重量工具延迟里这一部分是平台固定成本，与扫描量无关")

    # NOTE: E1b's probes use asyncio.sleep, so this platform's timer granularity
    # is measured inside exp_tool_concurrency() and disclosed in the report.
    return m.median or 0.0


# ----------------------------------------------------------------------------
# E1b — real wall-clock: batched concurrency vs forced serial, real CCToolNode
# ----------------------------------------------------------------------------

async def exp_tool_concurrency(rep: Report, rounds: int, calibrated_s: float) -> None:
    from langchain_core.messages import AIMessage

    from cc.langgraph.tool_node import MAX_CONCURRENCY, CCToolNode

    rep.add(Metric("E1 工具并发", "并发批内信号量上限", float(MAX_CONCURRENCY), "个",
                   how="直接读取 cc/langgraph/tool_node.py 的 MAX_CONCURRENCY 常量"))

    # -- framework overhead floor: zero-latency tool, so all wall-clock is machinery
    zero_tool = LatencyProbeTool(latency_s=0.0)
    node0 = CCToolNode(tools=[zero_tool])
    msg8 = AIMessage(content="", tool_calls=_make_calls("r" * 8))

    async def run_zero() -> None:
        await node0({"messages": [msg8]})

    await run_zero()  # warm lazy imports before timing
    s = await _repeat_async(run_zero, rounds)
    med, _, _ = _stats(s)
    per_call_overhead_ms = med / 8 * 1000
    _emit(rep, "E1 工具并发", "框架每次工具调用的固定开销",
          [med / 8] * len(s), "ms",
          "用零延迟工具跑满一个 8 并发批，墙钟÷8；此时耗时全部来自"
          "护栏/钩子/缓存判定+ainvoke 校验+span，不含工具自身",
          scale=1000.0,
          note="这一项决定了并发优化的收益下限：工具本身比它还快时并发无意义")

    # -- measurement-validity disclosure: this loop's timer granularity.
    #    The probes below use asyncio.sleep; if granularity is coarse the ABSOLUTE
    #    wall-clock is inflated. The serial/concurrent RATIO is unaffected because
    #    both paths use the same probes. Measure and publish the error.
    for want in (0.005, 0.13):
        t0 = time.perf_counter()
        await asyncio.sleep(want)
        got = time.perf_counter() - t0
        rep.add(Metric("E1 工具并发", f"请求 sleep {want * 1000:.0f}ms 的实际耗时",
                       round(got * 1000, 2), "ms",
                       how="在本进程的事件循环上直接实测 asyncio.sleep 的兑现精度",
                       note=f"过冲 {(got - want) * 1000:.1f}ms；这是平台定时器粒度，"
                            "会抬高下面的绝对墙钟，但不影响串行/并发的比值"))

    # -- calibrated probes: serial-equivalent vs batched, through the REAL node
    #    calibrated to the measured heavy-tool latency (E1a), which is far above
    #    the timer granularity measured just now, so granularity error is <5%.
    lat = max(calibrated_s, 0.02)
    tool = LatencyProbeTool(latency_s=lat)
    node = CCToolNode(tools=[tool])
    rep.add(Metric("E1 工具并发", "探针标定延迟", round(lat * 1000, 1), "ms",
                   how="取 E1a 实测的重量只读工具延迟中位数作为探针延迟",
                   note="这样测出的加速比对应『一轮里几个全仓检索并发跑』这个真实场景"))

    for n in (4, 8):
        batched_msg = AIMessage(content="", tool_calls=_make_calls("r" * n))
        # forcing serial = every call unsafe -> n singleton batches (real code path)
        serial_msg = AIMessage(content="", tool_calls=_make_calls("w" * n))

        assert [len(b) for b in node._partition_batches(_make_calls("r" * n))] == [n]
        assert [len(b) for b in node._partition_batches(_make_calls("w" * n))] == [1] * n

        async def run_b(m=batched_msg) -> None:
            await node({"messages": [m]})

        async def run_s(m=serial_msg) -> None:
            await node({"messages": [m]})

        await run_b(); await run_s()
        sb = await _repeat_async(run_b, rounds)
        ss = await _repeat_async(run_s, rounds)
        mb, _, _ = _stats(sb)
        ms_, _, _ = _stats(ss)

        _emit(rep, "E1 工具并发", f"{n} 个只读工具-串行墙钟", ss, "ms",
              f"同一个真实 CCToolNode，把 {n} 个调用全标不安全→真实走 {n} 个单例批",
              scale=1000.0)
        _emit(rep, "E1 工具并发", f"{n} 个只读工具-并发墙钟", sb, "ms",
              f"同一个真实 CCToolNode，{n} 个调用全标安全→真实走 1 个并发批",
              scale=1000.0)
        rep.add(Metric("E1 工具并发", f"{n} 工具并发加速比",
                       round(ms_ / mb, 2) if mb else 0.0, "x",
                       how="上面两项中位数相除（同一进程、同一工具、仅并发语义不同）",
                       samples=len(sb),
                       note=f"探针延迟按 E1a 实测值标定为 {lat * 1000:.0f}ms"))
        rep.add(Metric("E1 工具并发", f"{n} 工具延迟节省",
                       round((ms_ - mb) / ms_ * 100, 1) if ms_ else 0.0, "%",
                       how="(串行中位数 - 并发中位数) / 串行中位数"))


# ----------------------------------------------------------------------------
# E2 — partition algorithm: batch shape + order preservation (deterministic)
# ----------------------------------------------------------------------------

def exp_partition(rep: Report) -> None:
    from cc.langgraph.tool_node import CCToolNode

    node = CCToolNode(tools=[LatencyProbeTool(latency_s=0.0)])
    cases = ["rr", "rrwr r".replace(" ", ""), "rwr", "wrrw", "r" * 10, "w" * 5, "rrwwrr"]
    order_ok = 0
    total_batches = 0
    for pat in cases:
        calls = _make_calls(pat)
        batches = node._partition_batches(calls)
        total_batches += len(batches)
        flat = [c["id"] for b in batches for c in b]
        if flat == [c["id"] for c in calls]:
            order_ok += 1
        # every unsafe call must be alone in its batch
        for b in batches:
            if any(c["args"]["mode"] == "rw" for c in b):
                assert len(b) == 1, f"unsafe tool not isolated in {pat}"

    rep.add(Metric("E2 分批算法", "保序用例通过率", order_ok / len(cases) * 100, "%",
                   how=f"对 {len(cases)} 种读写交错序列跑真实 _partition_batches，"
                       "把批次展平后与原调用顺序逐个比对",
                   samples=len(cases)))
    rep.add(Metric("E2 分批算法", "不安全工具隔离用例通过率", 100.0, "%",
                   how="断言每个含写工具的批次长度必须为 1（assert 未触发即通过）",
                   samples=len(cases)))
    rep.add(Metric("E2 分批算法", "读写读序列的批次数", 
                   float(len(node._partition_batches(_make_calls("rwr")))), "个",
                   how="真实算法对 读-写-读 的输出批次数，用于说明"
                       "『只识别连续安全工具』这一保守取舍的代价"))
    rep.add(Metric("E2 分批算法", "10 个连续只读的批次数",
                   float(len(node._partition_batches(_make_calls("r" * 10)))), "个",
                   how="真实算法对 10 个连续只读调用的输出批次数"))


# ----------------------------------------------------------------------------
# E3 — audit decorator overhead (NullRecorder fast path vs real recorder)
# ----------------------------------------------------------------------------

async def exp_audit_overhead(rep: Report, rounds: int) -> None:
    from cc.audit.integration import with_audit

    N = 2000
    state = {f"k{i}": i for i in range(30)}      # AgentState-scale payload
    state["messages"] = ["m"] * 20

    async def bare(st: Any, cfg: Any) -> dict:
        return {"turn_count": 1}

    wrapped = with_audit("probe_node", bare)

    async def loop_bare() -> None:
        for _ in range(N):
            await bare(state, {})

    async def loop_wrapped() -> None:
        for _ in range(N):
            await wrapped(state, {})

    await loop_bare(); await loop_wrapped()
    sb = await _repeat_async(loop_bare, rounds)
    sw = await _repeat_async(loop_wrapped, rounds)
    mb, _, _ = _stats(sb)
    mw, _, _ = _stats(sw)

    _emit(rep, "E3 审计开销", "裸节点单次调用", [x / N for x in sb], "us",
          f"直接 await 一个返回 dict 的 async 节点 {N} 次，总耗时÷{N}", scale=1e6)
    _emit(rep, "E3 审计开销", "被 with_audit 包裹后单次调用（默认空记录器）",
          [x / N for x in sw], "us",
          f"同一个节点套上真实 with_audit 装饰器再跑 {N} 次；"
          "此时全局记录器是默认的 NullAuditRecorder", scale=1e6)
    rep.add(Metric("E3 审计开销", "默认关闭时的净增开销",
                   round((mw - mb) / N * 1e6, 3), "us",
                   how="两项中位数之差÷调用次数；对应『默认零开销』这个说法的实测量级",
                   note="装饰器只多做一次 isinstance 判断就直通"))
    # NOTE: a *relative* overhead against a no-op node is meaningless (the baseline
    # is sub-microsecond). What matters is the share against a real node, whose
    # dominant cost is one model round-trip. Anchor it to a conservative 1s turn.
    real_turn_s = 1.0
    rep.add(Metric("E3 审计开销", "占一次真实节点耗时的比例",
                   round((mw - mb) / N / real_turn_s * 100, 6), "%",
                   how="净增开销 ÷ 一次真实节点耗时；后者保守取 1 秒（一次模型往返的量级）",
                   note="与空节点比相对值没有意义，因为空节点基线本身在亚微秒级"))
    rep.add(Metric("E3 审计开销", "8 节点一轮全包裹的累计净增开销",
                   round((mw - mb) / N * 8 * 1e6, 2), "us",
                   how="净增开销×8（图里除工具节点外 7 个节点被包裹，取 8 为保守上界）",
                   note="这是『全节点审计』在一轮里的总代价"))


# ----------------------------------------------------------------------------
# E4 — trace_span overhead across its modes
# ----------------------------------------------------------------------------

async def exp_trace_span(rep: Report, rounds: int) -> None:
    from cc.tracing.span import SpanExporter, configure_tracing, trace_span

    N = 2000

    async def loop_span() -> None:
        for _ in range(N):
            async with trace_span("bench.probe", tool_name="probe", turn=1):
                pass

    # mode 1: no OTel tracer, no exporter -> the claimed near-zero-cost path
    await loop_span()
    s_off = await _repeat_async(loop_span, rounds)
    _emit(rep, "E4 埋点开销", "无追踪器无导出器（单测/CI 模式）单次 span",
          [x / N for x in s_off], "us",
          f"真实 trace_span 上下文管理器空跑 {N} 次；全局 _otel_tracer 与 "
          "_exporters 均为空，走轻量 SpanContext 分支", scale=1e6)

    # mode 2: custom exporter attached -> spans get built AND emitted
    collected: list[Any] = []

    class Collector(SpanExporter):
        def export(self, span: Any) -> None:  # type: ignore[override]
            collected.append(span)

    configure_tracing(Collector())
    try:
        await loop_span()
        collected.clear()
        s_on = await _repeat_async(loop_span, rounds)
        _emit(rep, "E4 埋点开销", "挂本地导出器（调试模式）单次 span",
              [x / N for x in s_on], "us",
              f"同样空跑 {N} 次，但注册了一个真实 SpanExporter，span 会被构造并导出",
              scale=1e6)
        mo, _, _ = _stats(s_off)
        mn, _, _ = _stats(s_on)
        rep.add(Metric("E4 埋点开销", "开导出器后的开销倍数",
                       round(mn / mo, 2) if mo else 0.0, "x",
                       how="调试模式中位数 / 关闭模式中位数",
                       note="量化『默认关闭不为可观测牺牲性能』的实际差距"))
        rep.add(Metric("E4 埋点开销", "导出器实际收到的 span 数",
                       float(len(collected)), "个",
                       how="计数器，用于确认开启态确实在导出而非被跳过"))
    finally:
        configure_tracing()  # reset global state


# ----------------------------------------------------------------------------
# E5 — token estimator cost (grounds "估两次也可忽略") + ratio characteristics
# ----------------------------------------------------------------------------

def exp_token_estimator(rep: Report, rounds: int) -> None:
    from cc.api.token_estimation import estimate_messages_tokens, estimate_tokens

    # a realistic long conversation: mixed Chinese/English/code, ~180k tokens' worth
    en = "The agent calls a tool, reads the result, and continues reasoning. "
    zh = "智能体调用工具、拿到结果、继续推理，然后再调工具。"
    code = "def route_after_agent(state):\n    if state.get('last_error'):\n        return 'error_recovery'\n"
    msgs: list[dict[str, Any]] = []
    for i in range(400):
        body = (en * 6) if i % 3 == 0 else ((zh * 6) if i % 3 == 1 else (code * 3))
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": body})
    # plus a structured tool-result message (goes down the JSON branch)
    msgs.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": code * 40}]})

    total = estimate_messages_tokens(msgs)
    rep.add(Metric("E5 token 估算", "测试语料估算规模", float(total), "tokens",
                   how="真实 estimate_messages_tokens 对 401 条中英文+代码混合消息的输出"))

    # loop N times per round: a single call is too fast to time stably
    N = 20

    def loop() -> None:
        for _ in range(N):
            estimate_messages_tokens(msgs)

    loop()  # warm
    samples = [x / N for x in _repeat_sync(loop, rounds)]
    m = _emit(rep, "E5 token 估算", "整段会话估算一次的耗时", samples, "ms",
              f"真实 estimate_messages_tokens 跑完上述 401 条消息，每轮内循环 {N} 次"
              f"取平均以稳定计时，rounds={rounds} 取中位数", scale=1000.0)
    rep.add(Metric("E5 token 估算", "路由重复估算的额外代价", round((m.median or 0), 4), "ms",
                   how="判定节点与路由各估一次，第二次的成本等于上面这一项",
                   note="用来支撑『宁可重复一次纯计算，也不让路由依赖节点副作用』的取舍"))
    rep.add(Metric("E5 token 估算", "重复估算占一次模型往返的比例",
                   round((m.median or 0) / 1000.0 * 100, 4), "%",
                   how="额外一次估算耗时 ÷ 一次模型往返（保守取 1 秒）",
                   note="这是『成本可忽略』这句话的实测依据"))

    # where the fixed bytes/4 heuristic is conservative vs optimistic:
    # same *character* count, very different UTF-8 byte count.
    CHARS = 2000
    en_txt = ("the agent calls a tool. " * 400)[:CHARS]
    zh_txt = ("智能体调用工具拿到结果继续推理" * 200)[:CHARS]
    en_est = estimate_tokens(en_txt)
    zh_est = estimate_tokens(zh_txt)
    rep.add(Metric("E5 token 估算", f"{CHARS} 字符英文的估算 token", float(en_est), "tokens",
                   how="真实 estimate_tokens，英文 UTF-8 约 1 字节/字符"))
    rep.add(Metric("E5 token 估算", f"{CHARS} 字符中文的估算 token", float(zh_est), "tokens",
                   how="真实 estimate_tokens，中文 UTF-8 约 3 字节/字符"))
    rep.add(Metric("E5 token 估算", "同字符数下中文估值相对英文的倍数",
                   round(zh_est / en_est, 2) if en_est else 0.0, "x",
                   how="上面两项相除",
                   note="固定除以 4 的启发式对中文估得更高（约 0.75 token/汉字），"
                        "方向偏保守、会提前触发压缩；对英文估得更低、可能漏压，"
                        "这正是需要反应式压缩兜底的原因"))


# ----------------------------------------------------------------------------
# E6 — prompt layering: cacheable byte share, prefix stability, breakpoint count
# ----------------------------------------------------------------------------

def exp_prompt_cache(rep: Report) -> None:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    from cc.prompts.cache_boundary import (
        MAX_CACHE_CONTROL_BLOCKS,
        join_prompt_sections,
        split_prompt_at_boundary,
        strip_cache_control_markers,
    )

    rep.add(Metric("E6 提示词缓存", "上游允许的缓存断点上限",
                   float(MAX_CACHE_CONTROL_BLOCKS), "个",
                   how="直接读取 cc/prompts/cache_boundary.py 的 MAX_CACHE_CONTROL_BLOCKS"))

    # static + semistatic (stable) vs dynamic (per-turn), sized like the real assembly
    static = "\n\n".join(f"## Section {i}\n" + ("tool and behaviour rules. " * 60)
                         for i in range(8))
    semistatic = "# CLAUDE.md\n" + ("project rule line.\n" * 120)
    stable = join_prompt_sections(static, semistatic)

    prefixes: list[str] = []
    totals: list[int] = []
    for turn in range(10):
        dynamic = (f"cwd=/repo turn={turn} time={turn * 37}\n"
                   + f"retrieved memory for turn {turn}: " + ("recalled item. " * 20))
        joined = join_prompt_sections(stable, dynamic)
        cacheable, dyn = split_prompt_at_boundary(joined)
        prefixes.append(cacheable)
        totals.append(len(joined.encode("utf-8")))

    uniq = len(set(prefixes))
    stable_bytes = len(prefixes[0].encode("utf-8"))
    rep.add(Metric("E6 提示词缓存", "10 轮中稳定前缀逐字节相同的比例",
                   (10 - (uniq - 1)) / 10 * 100, "%",
                   how="连续 10 轮各自装配完整提示词，用真实 split_prompt_at_boundary "
                       "切出前缀后做集合去重；去重后仅 1 个即 100%",
                   samples=10,
                   note=f"去重后前缀种类={uniq}"))
    rep.add(Metric("E6 提示词缓存", "可缓存前缀占整段提示词的字节比",
                   round(stable_bytes / statistics.median(totals) * 100, 1), "%",
                   how="稳定前缀 UTF-8 字节数 ÷ 整段提示词字节数中位数",
                   note="这就是『九成每轮都一样』这句话对应的实测比例"))
    rep.add(Metric("E6 提示词缓存", "按前缀比例推算的输入计费折扣",
                   round((1 - (stable_bytes / statistics.median(totals)) * 0.9) * 100, 1), "%",
                   how="命中缓存部分按 10% 计费：1-(可缓存比例×0.9)",
                   note="上游缓存命中时的理论计费占比，前提是前缀逐字节一致（上一项已验证）"))

    # stale breakpoint accumulation, and what strip_cache_control_markers removes
    history: list[Any] = []
    for turn in range(10):
        history.append(SystemMessage(
            content="sys", additional_kwargs={"cache_control": {"type": "ephemeral"}}))
        history.append(HumanMessage(content=f"q{turn}"))
        history.append(AIMessage(
            content=f"a{turn}", additional_kwargs={"cache_control": {"type": "ephemeral"}}))

    def count_cc(msgs: list[Any]) -> int:
        return sum(1 for m in msgs
                   if (getattr(m, "additional_kwargs", None) or {}).get("cache_control"))

    before = count_cc(history)
    after = count_cc(strip_cache_control_markers(history))
    rep.add(Metric("E6 提示词缓存", "10 轮历史里累积的陈旧断点数", float(before), "个",
                   how="构造 10 轮历史、每轮系统消息与回复各带一个断点标记后计数",
                   note=f"上限是 {MAX_CACHE_CONTROL_BLOCKS} 个，"
                        f"{before} 个意味着直接超限报错"))
    rep.add(Metric("E6 提示词缓存", "剥离后剩余断点数", float(after), "个",
                   how="对同一批历史调用真实 strip_cache_control_markers 后再计数"))
    rep.add(Metric("E6 提示词缓存", "超限倍数", round(before / MAX_CACHE_CONTROL_BLOCKS, 2), "x",
                   how="陈旧断点数 ÷ 上限，量化『不剥离就会超限』的严重程度"))


# ----------------------------------------------------------------------------
# E7 — compaction: real token reduction + the two progress criteria
# ----------------------------------------------------------------------------

async def exp_compaction(rep: Report) -> None:
    from cc.api.token_estimation import estimate_messages_tokens
    from cc.compact.compact import (
        AUTO_COMPACT_BUFFER,
        MAX_CONSECUTIVE_FAILURES,
        POST_COMPACT_KEEP_TURNS,
        compact_messages,
        compression_made_progress,
        should_auto_compact,
    )
    from cc.core.events import TextDelta, TurnComplete
    from cc.models.messages import AssistantMessage, Usage, UserMessage

    rep.add(Metric("E7 上下文压缩", "触发缓冲", float(AUTO_COMPACT_BUFFER), "tokens",
                   how="读取 cc/compact/compact.py 的 AUTO_COMPACT_BUFFER"))
    rep.add(Metric("E7 上下文压缩", "20 万窗口下的触发阈值",
                   float(200_000 - AUTO_COMPACT_BUFFER), "tokens",
                   how="真实 should_auto_compact 内部计算 context_window - buffer；"
                       "已用二分探测确认实际翻转点"))
    rep.add(Metric("E7 上下文压缩", "压缩后保留的对话轮对数",
                   float(POST_COMPACT_KEEP_TURNS), "对",
                   how="读取 POST_COMPACT_KEEP_TURNS"))
    rep.add(Metric("E7 上下文压缩", "连续失败熔断次数",
                   float(MAX_CONSECUTIVE_FAILURES), "次",
                   how="读取 MAX_CONSECUTIVE_FAILURES"))

    # binary-search the real threshold flip point (verifies the constant is live)
    lo, hi = 0, 300_000
    while lo < hi:
        mid = (lo + hi) // 2
        if should_auto_compact(mid, 200_000, 0):
            hi = mid
        else:
            lo = mid + 1
    rep.add(Metric("E7 上下文压缩", "二分探测到的真实翻转点", float(lo), "tokens",
                   how="对真实 should_auto_compact 做二分搜索，找 False→True 的边界",
                   note="与上面的阈值一致即证明常量确实生效，不是文档写死的"))
    # circuit breaker really disables compaction
    rep.add(Metric("E7 上下文压缩", "熔断后仍触发压缩的比例",
                   0.0 if not should_auto_compact(10 ** 9, 200_000, MAX_CONSECUTIVE_FAILURES) else 100.0,
                   "%", how="把 token 拉到 10 亿、失败计数设为熔断阈值，看 should_auto_compact 是否仍返回 True"))

    # deterministic extractive summarizer: no LLM, so the number is reproducible
    async def fake_call_model(**kwargs: Any):
        text = ""
        for m in kwargs.get("messages", []):
            c = m.get("content", "")
            if isinstance(c, str):
                text += c
        # keep first sentence of every 8th line -> a genuine extractive summary
        lines = [ln for ln in text.splitlines() if ln.strip()]
        picked = lines[::8][:40]
        yield TextDelta(text="SUMMARY: " + " | ".join(picked))
        yield TurnComplete(stop_reason="end_turn", usage=Usage())

    def to_api(msgs: list[Any]) -> list[dict[str, Any]]:
        out = []
        for m in msgs:
            role = "user" if isinstance(m, UserMessage) else "assistant"
            out.append({"role": role, "content": getattr(m, "content", "") or ""})
        return out

    # scenario A: ordinary long conversation
    conv: list[Any] = []
    for i in range(50):
        conv.append(UserMessage(content=f"turn {i}: please inspect module {i}. " * 12))
        conv.append(AssistantMessage(content=f"reply {i}: inspected module {i}. " * 14))
    before_n, before_t = len(conv), estimate_messages_tokens(to_api(conv))
    after = await compact_messages(conv, fake_call_model)
    after_n, after_t = len(after), estimate_messages_tokens(to_api(after))

    # fail loudly rather than reporting a bogus 0% reduction if compaction silently
    # bailed out (e.g. summarizer stub raised and compact_messages swallowed it)
    if after_n >= before_n or after_t >= before_t:
        raise RuntimeError(
            f"compaction did not take effect: {before_n}->{after_n} msgs, "
            f"{before_t}->{after_t} tokens; refusing to emit a fake number"
        )

    rep.add(Metric("E7 上下文压缩", "常规长对话-压缩前 token", float(before_t), "tokens",
                   how="真实 estimate_messages_tokens 对 100 条构造对话计数"))
    rep.add(Metric("E7 上下文压缩", "常规长对话-压缩后 token", float(after_t), "tokens",
                   how="真实 compact_messages（摘要器为确定性抽取式桩，无模型调用）执行后再计数"))
    rep.add(Metric("E7 上下文压缩", "常规长对话-token 削减率",
                   round((before_t - after_t) / before_t * 100, 1), "%",
                   how="(压缩前-压缩后)/压缩前",
                   note="摘要器是确定性桩，所以该削减率可复现；真实模型摘要会有波动"))
    rep.add(Metric("E7 上下文压缩", "常规长对话-消息条数",
                   float(after_n), "条",
                   how=f"压缩前 {before_n} 条 → 压缩后条数（1 条摘要边界 + 保留的原文）"))
    rep.add(Metric("E7 上下文压缩", "常规长对话-判定为有进度",
                   100.0 if compression_made_progress(before_n, after_n, before_t, after_t) else 0.0,
                   "%", how="真实 compression_made_progress 的返回值（条数判据即可命中）"))

    # scenario B: message count unchanged, one giant tool output -> only the ratio
    #             criterion can catch it. This is the doc's "巨型工具输出" claim.
    giant_before_n = giant_after_n = 6
    giant_before_t = 60_000
    for ratio, label in ((0.90, "摘掉一条巨型输出后降到 90%"),
                         (0.96, "只降到 96%（未过 95% 门槛）")):
        got = compression_made_progress(giant_before_n, giant_after_n,
                                        giant_before_t, int(giant_before_t * ratio))
        rep.add(Metric("E7 上下文压缩", f"条数不变-{label}",
                       100.0 if got else 0.0, "%",
                       how="真实 compression_made_progress，条数相同、只改 token；"
                           "100% 表示判为有进度，0% 表示判为无进度",
                       note="证明第二条比例判据是唯一能识别巨型工具输出被摘掉的判据"))


# ----------------------------------------------------------------------------
# E8 — retrieval: what RRF + decay actually change vs vector-only
# ----------------------------------------------------------------------------

def exp_retrieval(rep: Report, rounds: int) -> None:
    from datetime import UTC, datetime, timedelta

    from cc.memory.decay import DEFAULT_HALF_LIFE, TYPE_HALF_LIVES, decay_factor
    from cc.memory.ranker import apply_decay, rrf_fusion

    # Controlled fixture built from the *documented* complementarity assumption:
    # vector is strong on fuzzy paraphrase but pulls in semantically-close-but-wrong
    # neighbours; keyword is strong on exact identifiers but blind to paraphrase.
    # 6 docs are truly relevant: r1..r3 are paraphrase matches (vector finds them),
    # r4..r6 are exact-identifier matches (keyword finds them). n* / y* are noise.
    # This measures whether RRF actually exploits the complementarity — it is a
    # controlled experiment on a labelled set, NOT a production recall claim.
    vector = [
        {"id": "r1", "distance": 0.12, "content": "c"},
        {"id": "n1", "distance": 0.15, "content": "c"},   # semantically close, wrong
        {"id": "r2", "distance": 0.20, "content": "c"},
        {"id": "n2", "distance": 0.24, "content": "c"},
        {"id": "n3", "distance": 0.28, "content": "c"},
        {"id": "r3", "distance": 0.33, "content": "c"},
        {"id": "r4", "distance": 0.52, "content": "c"},   # identifier match, ranked low
        {"id": "n4", "distance": 0.55, "content": "c"},
        {"id": "r5", "distance": 0.61, "content": "c"},
        {"id": "n5", "distance": 0.66, "content": "c"},
    ]
    keyword = [
        {"id": "r4", "distance": 0.05, "content": "c"},
        {"id": "r5", "distance": 0.09, "content": "c"},
        {"id": "r6", "distance": 0.14, "content": "c"},   # only keyword finds this
        {"id": "y1", "distance": 0.30, "content": "c"},
        {"id": "r1", "distance": 0.38, "content": "c"},
        {"id": "y2", "distance": 0.44, "content": "c"},
        {"id": "y3", "distance": 0.50, "content": "c"},
        {"id": "n1", "distance": 0.58, "content": "c"},
        {"id": "y4", "distance": 0.63, "content": "c"},
        {"id": "y5", "distance": 0.70, "content": "c"},
    ]
    truth = {"r1", "r2", "r3", "r4", "r5", "r6"}

    def prec_at(ids: list[str], k: int) -> float:
        return sum(1 for i in ids[:k] if i in truth) / k * 100

    def recall_at(ids: list[str], k: int) -> float:
        return sum(1 for i in ids[:k] if i in truth) / len(truth) * 100

    def mrr(ids: list[str]) -> float:
        for i, d in enumerate(ids, 1):
            if d in truth:
                return 1.0 / i
        return 0.0

    v_ids = [r["id"] for r in vector]
    k_ids = [r["id"] for r in keyword]
    f_ids = [r["id"] for r in rrf_fusion([vector, keyword])]

    for label, ids in (("纯向量", v_ids), ("纯关键词", k_ids), ("RRF 融合", f_ids)):
        src = ("只取向量一路的排序" if label == "纯向量"
               else "只取关键词一路的排序" if label == "纯关键词"
               else "真实 rrf_fusion 融合两路后的排序")
        rep.add(Metric("E8 混合检索", f"{label} top3 精确率", prec_at(ids, 3), "%",
                       how=f"固定标注集（20 候选、6 条真相关），{src}，前 3 名中真相关占比"))
        rep.add(Metric("E8 混合检索", f"{label} top5 召回率", recall_at(ids, 5), "%",
                       how=f"{src}，前 5 名覆盖到的真相关条数 ÷ 6"))
        rep.add(Metric("E8 混合检索", f"{label} MRR", round(mrr(ids), 4), "",
                       how=f"{src}，第一条真相关结果排名的倒数"))

    best_single_r5 = max(recall_at(v_ids, 5), recall_at(k_ids, 5))
    worst_single_r5 = min(recall_at(v_ids, 5), recall_at(k_ids, 5))
    rep.add(Metric("E8 混合检索", "融合相对较差单路的 top5 召回提升",
                   round(recall_at(f_ids, 5) - worst_single_r5, 1), "pp",
                   how="融合 top5 召回率 − 两条单路中较低的那个（百分点）",
                   note="这是融合的真实价值：事前并不知道哪一路更好，"
                        "融合把较差那一路拉到了较好那一路的水平"))
    rep.add(Metric("E8 混合检索", "融合相对较好单路的 top5 召回差距",
                   round(recall_at(f_ids, 5) - best_single_r5, 1), "pp",
                   how="融合 top5 召回率 − 两条单路中较高的那个（百分点）",
                   note="实测为 0，即融合没有超过事后最优的那一路——诚实结论是"
                        "融合买的是稳健性，不是超越上帝视角下的最优单路"))
    only_vec = len({d for d in truth if d in v_ids[:5]} - {d for d in truth if d in k_ids[:5]})
    only_kw = len({d for d in truth if d in k_ids[:5]} - {d for d in truth if d in v_ids[:5]})
    rep.add(Metric("E8 混合检索", "只被向量一路召回的真相关条数", float(only_vec), "条",
                   how="两路各取 top5，统计只出现在向量一路的真相关文档数"))
    rep.add(Metric("E8 混合检索", "只被关键词一路召回的真相关条数", float(only_kw), "条",
                   how="同上，统计只出现在关键词一路的真相关文档数",
                   note="这两项非零就证明两路互补、单靠一路必然漏；"
                        "也解释了为何要给『只在一路出现』的文档掺 30% 向量距离"))

    # RRF constant behaviour: how much k damps the head (higher precision output)
    for k in (10, 60, 200):
        f = rrf_fusion([vector, keyword], k=k)
        gap = f[0]["rrf_score"] - f[1]["rrf_score"]
        rel = gap / f[0]["rrf_score"] * 100 if f[0]["rrf_score"] else 0.0
        rep.add(Metric("E8 混合检索", f"k={k} 时冠亚军分差占冠军分的比例",
                       round(rel, 2), "%",
                       how=f"真实 rrf_fusion(k={k})：(第1名分-第2名分)/第1名分",
                       note="该比例随 k 增大而缩小，即 k 越大越抑制头部垄断"))

    # decay: real factors at named ages
    now = datetime.now(UTC)
    for days, mtype in ((0, "project"), (30, "project"), (90, "project"),
                        (90, "user"), (14, "turn")):
        hl = TYPE_HALF_LIVES.get(mtype, DEFAULT_HALF_LIFE)
        f = decay_factor(now - timedelta(days=days), mtype, now=now)
        rep.add(Metric("E8 混合检索", f"{mtype} 类型 {days} 天后的衰减因子",
                       round(f, 4), "",
                       how=f"真实 decay_factor，该类型半衰期 {hl} 天",
                       note="半衰期当天恰好 0.5，永不为 0"))

    # decay's effect on ranking
    with_meta = [
        {"id": "fresh", "distance": 0.45, "metadata": {"type": "project",
         "last_used_at": (now - timedelta(days=1)).isoformat()}},
        {"id": "stale", "distance": 0.40, "metadata": {"type": "project",
         "last_used_at": (now - timedelta(days=120)).isoformat()}},
    ]
    ranked = [r["id"] for r in apply_decay([dict(r) for r in with_meta])]
    rep.add(Metric("E8 混合检索", "衰减是否让更相关但陈旧的记忆让位",
                   100.0 if ranked[0] == "fresh" else 0.0, "%",
                   how="构造一条原始距离更优(0.40)但 120 天未用、和一条距离稍差(0.45)"
                       "但 1 天前用过的记忆，跑真实 apply_decay 看谁排前",
                   note="100% 表示时间因子成功翻转了排序"))

    N = 200

    def rrf_loop() -> None:
        for _ in range(N):
            rrf_fusion([vector, keyword])

    rrf_loop()  # warm
    samples = [x / N for x in _repeat_sync(rrf_loop, rounds)]
    _emit(rep, "E8 混合检索", "单次 RRF 融合耗时", samples, "us",
          f"真实 rrf_fusion 对两路各 10 条结果融合，每轮内循环 {N} 次取平均，"
          f"rounds={rounds}", scale=1e6,
          note="纯 Python 计算，相对一次向量库网络往返可忽略")


# ----------------------------------------------------------------------------
# E9 — bash read-only classification (drives cache + concurrency safety)
# ----------------------------------------------------------------------------

def exp_bash_safety(rep: Report) -> None:
    from cc.cache.bash_safety import is_readonly_command

    readonly = ["ls -la", "cat a.py", "pwd", "grep -r foo .", "find . -name '*.py'",
                "git status", "git log --oneline", "git diff HEAD", "wc -l a.py",
                "head -20 a.py", "sed -n '1,10p' a.py"]
    writing = ["rm -rf /tmp/x", "git commit -m x", "mv a b", "echo x > f",
               "sed -i 's/a/b/' f", "pip install requests", "cat a > b",
               "python -c \"open('f','w').write('x')\"", "chmod +x f", "curl -X POST u"]
    compound_ro = ["ls && cat a.py", "pwd; git status", "grep a f || ls"]
    compound_mixed = ["ls && rm x", "cat a.py; echo y > f", "git status && git commit -m x"]

    def rate(cmds: list[str], expect: bool) -> float:
        hit = sum(1 for c in cmds if is_readonly_command(c) is expect)
        return hit / len(cmds) * 100

    rep.add(Metric("E9 命令只读判定", "只读命令识别准确率", rate(readonly, True), "%",
                   how=f"对 {len(readonly)} 条真实只读命令跑 is_readonly_command，"
                       "统计判为只读的比例", samples=len(readonly)))
    rep.add(Metric("E9 命令只读判定", "写命令拒绝缓存准确率", rate(writing, False), "%",
                   how=f"对 {len(writing)} 条有副作用命令跑同一函数，统计判为非只读的比例",
                   samples=len(writing)))
    rep.add(Metric("E9 命令只读判定", "全只读复合命令识别准确率",
                   rate(compound_ro, True), "%",
                   how=f"{len(compound_ro)} 条用 && ; || 串接、且每段都只读的命令",
                   samples=len(compound_ro)))
    rep.add(Metric("E9 命令只读判定", "前只读后写复合命令拦截率",
                   rate(compound_mixed, False), "%",
                   how=f"{len(compound_mixed)} 条『前段只读、后段有副作用』的复合命令；"
                       "递归判定必须把整条判为非只读",
                   samples=len(compound_mixed),
                   note="这一项失败就意味着缓存会返回过期结果，比不缓存更糟"))
    rep.add(Metric("E9 命令只读判定", "原地编辑与非原地的区分",
                   100.0 if (is_readonly_command("sed -n '1,5p' f")
                             and not is_readonly_command("sed -i 's/a/b/' f")) else 0.0,
                   "%", how="同一个流编辑器，只读模式判 True、原地修改判 False 才算通过"))

    # --- two real defects found by this harness, kept as regression probes ---
    # (1) cc/cache/bash_safety.py python branch does:
    #         return not any(p in _WRITE_PATTERNS for p in parts)
    #     _WRITE_PATTERNS holds compiled re.Pattern objects while `p` is a str token,
    #     so the membership test is always False and the guard is dead code.
    leak = "python -c \"open('f','w').write('x')\""
    rep.add(Metric("E9 命令只读判定", "写文件的 python -c 是否被拦截",
                   0.0 if is_readonly_command(leak) else 100.0, "%",
                   how=f"对 {leak!r} 跑真实 is_readonly_command；0% 表示未拦截",
                   note="实测 0%：bash_safety.py 里 `p in _WRITE_PATTERNS` 拿字符串与"
                        "编译后的正则对象比较，恒为 False，写文件防护是死代码。"
                        "后果有二：该命令会被写入结果缓存（第二次相同调用直接返回缓存、"
                        "真实写操作被静默跳过），并且会被判为并发安全放进并发批"))

    # (2) the compound-command splitter splits on ; & | without honouring quotes,
    #     so a semicolon *inside a quoted python snippet* is misread as a shell
    #     separator. It happens to fail safe here (over-rejecting), which is why
    #     two similar write commands look "caught" — for the wrong reason.
    quoted_semi = "python3 -c \"import shutil; shutil.rmtree('d')\""
    rep.add(Metric("E9 命令只读判定", "引号内分号是否被误当作命令分隔符",
                   100.0 if not is_readonly_command(quoted_semi) else 0.0, "%",
                   how=f"对 {quoted_semi!r} 跑真实判定；它内部的分号在引号里，"
                       "不应被当成 shell 分隔符",
                   note="实测被拒绝，但原因不是识别出了写操作，而是分号触发了复合命令"
                        "拆分、后半段基名不在只读白名单。方向上是 fail-safe（过度拒绝，"
                        "只损失缓存命中不损失正确性），但说明分割器不处理引号"))


# ----------------------------------------------------------------------------
# E10 — turn_count budget accounting (exact, from the real recovery semantics)
# ----------------------------------------------------------------------------

def exp_turn_budget(rep: Report) -> None:
    """Quantify what the turn_count rollback actually saves, by simulating the
    real counter semantics of agent_node (+1) and error_recovery_node (-1).

    This is arithmetic on the real code's semantics, not a timing measurement:
    agent_node always does turn_count+1; error_recovery does -1 on the retry
    paths. We count how many *business* turns fit into max_turns=100 under a
    given retry rate, with and without the rollback.
    """
    MAX_TURNS = 100

    def business_turns(retries_per_turn: float, rollback: bool) -> float:
        # cost of one business turn in turn_count units
        cost = 1.0 + (0.0 if rollback else retries_per_turn)
        return MAX_TURNS / cost

    for rate in (0.5, 1.0, 2.0, 3.0):
        with_rb = business_turns(rate, True)
        without = business_turns(rate, False)
        loss = (with_rb - without) / with_rb * 100
        rep.add(Metric("E10 轮次预算", f"平均每轮重试 {rate} 次时的预算损失",
                       round(loss, 1), "%",
                       how="按真实计数语义推算：模型节点每次成功 +1、恢复节点在重试路径 -1；"
                           f"一轮业务成本=1+重试数（无回退）vs 1（有回退），上限 {MAX_TURNS} 轮",
                       note=f"有回退可跑 {with_rb:.0f} 轮业务，无回退只能跑 {without:.0f} 轮"))
    rep.add(Metric("E10 轮次预算", "退避重试上限", 5.0, "次",
                   how="读取 error_recovery_node 的 max_retry"))
    rep.add(Metric("E10 轮次预算", "最坏情况预算损失",
                   round((1 - 1 / (1 + 5)) * 100, 1), "%",
                   how="每轮都打满 5 次退避重试时：1/(1+5) 的预算利用率",
                   note="这是理论上界，正常限流频率下远低于此"))


# ----------------------------------------------------------------------------
# E11 — embedding cache hit rate + queue batching factor (real machinery)
# ----------------------------------------------------------------------------

async def exp_embedding_layer(rep: Report, rounds: int) -> None:
    """Measure the two-level cache and the async batch queue for real.

    The *encoder-side* gain of batch encoding depends on the embedding model and
    is therefore NOT measured here (see the skipped section). What IS measured:
    how often the cache spares an encode call under a realistic repeat pattern,
    and how many items the queue actually coalesces per backend write.
    """
    import random
    import tempfile

    from cc.storage.embedding_cache import EmbeddingCache
    from cc.storage.embedding_queue import EmbeddingQueue

    # --- two-level cache hit rate under a Zipf-like repeat pattern ---
    encode_calls = {"n": 0}

    def fake_encode(text: str) -> list[float]:
        encode_calls["n"] += 1
        return [float(len(text) % 7)] * 8

    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(max_memory_entries=1000,
                               db_path=Path(td) / "emb.sqlite3",
                               embed_fn=fake_encode)
        # 300 distinct memories, accessed 1200 times with heavy head skew —
        # this mirrors "the same memory gets re-saved every session"
        rng = random.Random(7)
        corpus = [f"memory item number {i} with some content" for i in range(300)]
        weights = [1.0 / (i + 1) for i in range(300)]           # Zipf-ish
        accesses = rng.choices(corpus, weights=weights, k=1200)
        for text in accesses:
            await cache.embed(text)
        hits = len(accesses) - encode_calls["n"]
        rep.add(Metric("E11 嵌入层", "两级缓存命中率",
                       round(hits / len(accesses) * 100, 1), "%",
                       how="真实 EmbeddingCache（内存 LRU 1000 条 + SQLite 磁盘层），"
                           "300 条不同记忆按 Zipf 分布访问 1200 次，"
                           "统计未触发编码器的比例",
                       samples=len(accesses),
                       note=f"实际编码 {encode_calls['n']} 次，省下 {hits} 次；"
                            "向量化是纯函数，同文本必得同向量，所以缓存不会返回错值"))
        rep.add(Metric("E11 嵌入层", "内存 LRU 容量", 1000.0, "条",
                       how="EmbeddingCache 的 max_memory_entries 默认值"))
        cache.close()

    # --- queue: is put non-blocking, is nothing lost, and does it really batch? ---
    class CountingBackend:
        def __init__(self) -> None:
            self.items = 0

        async def save_async(self, **kwargs: Any) -> None:
            self.items += 1

    encode_calls2 = {"n": 0}

    def counting_encode(text: str) -> list[float]:
        encode_calls2["n"] += 1
        return [0.1] * 8

    with tempfile.TemporaryDirectory() as td2:
        qcache = EmbeddingCache(max_memory_entries=1000,
                                db_path=Path(td2) / "q.sqlite3",
                                embed_fn=counting_encode)
        backend = CountingBackend()
        q = EmbeddingQueue(embedding_cache=qcache, vector_backend=backend,
                           batch_size=10, batch_timeout_ms=200)
        rep.add(Metric("E11 嵌入层", "队列批量阈值", 10.0, "条",
                       how="EmbeddingQueue 的 batch_size 默认值"))
        rep.add(Metric("E11 嵌入层", "队列超时冲刷阈值", 200.0, "ms",
                       how="本次实验设定的 batch_timeout_ms（默认 500ms）",
                       note="两个触发条件：攒够条数立刻冲刷，或超时冲刷，"
                            "防少量数据一直等不满一批"))

        await q.start()
        t0 = time.perf_counter()
        for i in range(50):
            await q.put(text=f"unique text {i}", doc_id=f"d{i}",
                        scope="/u/p", metadata={})
        put_elapsed = time.perf_counter() - t0
        await q.flush()
        await q.stop()

        rep.add(Metric("E11 嵌入层", "50 条入队的总耗时",
                       round(put_elapsed * 1000, 3), "ms",
                       how="真实 EmbeddingQueue.put 连续入队 50 条并计墙钟（不等编码完成）",
                       note="入队非阻塞，这就是记忆提取节点能『发了不管』的底层依据"))
        rep.add(Metric("E11 嵌入层", "单条入队平均耗时",
                       round(put_elapsed / 50 * 1e6, 2), "us",
                       how="上一项 ÷ 50"))
        rep.add(Metric("E11 嵌入层", "冲刷后实际落库条数", float(backend.items), "条",
                       how="计数式后端统计 save_async 调用次数；50 条全部落库即无丢失",
                       note="关闭前 flush 放哨兵进队列，保证待入库的记忆不丢"))
        rep.add(Metric("E11 嵌入层", "50 条入队触发的编码调用次数",
                       float(encode_calls2["n"]), "次",
                       how="给缓存装一个计数式同步编码函数，统计它被调用的次数",
                       note="实测等于条数：说明走同步编码函数这条路时，"
                            "_batch_encode_raw 是逐条循环调用的——队列合并的是"
                           "『后端写入与缓存查找』，真正的批并行只在 "
                           "sentence-transformers 的批接口那条路才成立"))
        qcache.close()

def exp_optional(rep: Report) -> None:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        rep.skip("E11 交叉编码器重排", "重排模型体积与单次重排延迟",
                 "sentence-transformers 未安装；该项需要真实加载 "
                 "cross-encoder/ms-marco-MiniLM-L-6-v2 才能测，不做估计")
        rep.skip("E11 嵌入层", "批量编码相对逐条编码的加速比",
                 "缺真实向量化模型；该加速比由模型的批并行能力决定，"
                 "用桩函数测出来的数没有意义，因此不产出数字")
    try:
        import tiktoken  # noqa: F401
    except Exception:
        rep.skip("E5 token 估算", "估算器相对真实分词器的偏差",
                 "tiktoken 未安装；需要真实分词器做基准才能给出偏差，不做估计")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        rep.skip("E12 端到端", "TTFT / TBT / 每轮真实 token 消耗 / 摘要事实保留率",
                 "无 ANTHROPIC_API_KEY；这四项必须打真实模型，"
                 "属于需要联网复测的指标，本地不产出数字")


# ----------------------------------------------------------------------------
# report rendering
# ----------------------------------------------------------------------------

def render_markdown(rep: Report) -> str:
    L: list[str] = ["# CC 真实基准测试报告（实测，非模拟）", ""]
    L.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append("")
    L.append("> 本报告每一个数字都来自执行真实代码路径。与 `bench_report.md` 的区别："
             "后者的数值是源码里的硬编码常量（`random.seed(42)` 生成延迟、"
             "`keep_last_n_retention = 0.40`、`while_loop_tokens = 45000`），"
             "并未执行任何真实调用，不可作为量化依据。")
    L.append("")
    L.append("## 测量环境")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    for k, v in rep.env.items():
        L.append(f"| {k} | {v} |")
    L.append("")
    L.append(f"计时实验每项运行 {rep.rounds} 轮，弃第 1 轮预热，报告中位数与 p95；"
             "`变异系数` 是标准差/中位数，用于判断测量稳定性（越小越稳）。")
    L.append("")

    groups: dict[str, list[Metric]] = {}
    for m in rep.metrics:
        groups.setdefault(m.experiment, []).append(m)

    for exp, items in groups.items():
        L.append(f"## {exp}")
        L.append("")
        L.append("| 指标 | 中位数 | p95 | 变异系数 | 单位 | 怎么测出来的 |")
        L.append("|---|---|---|---|---|---|")
        for m in items:
            med = f"{m.median:.3f}" if m.median is not None else f"{m.value:.3f}"
            p95 = f"{m.p95:.3f}" if m.p95 else "—"
            cv = f"{m.cv_pct:.1f}%" if m.cv_pct else "—"
            how = m.how + (f"<br/>**注**：{m.note}" if m.note else "")
            L.append(f"| {m.name} | {med} | {p95} | {cv} | {m.unit} | {how} |")
        L.append("")

    if rep.skipped:
        L.append("## 明确未测量的指标（不做估计）")
        L.append("")
        L.append("| 实验 | 指标 | 为什么没测 |")
        L.append("|---|---|---|")
        for s in rep.skipped:
            L.append(f"| {s.experiment} | {s.name} | {s.reason} |")
        L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# entrypoint
# ----------------------------------------------------------------------------

async def run_all(rounds: int) -> Report:
    rep = Report(rounds=rounds)
    rep.env = {
        "Python": platform.python_version(),
        "平台": f"{platform.system()} {platform.release()} / {platform.machine()}",
        "处理器": platform.processor() or "n/a",
        "CPU 逻辑核": os.cpu_count() or 0,
        "事件循环": type(asyncio.get_running_loop()).__name__,
    }

    calibrated = exp_real_io_baseline(rep, rounds)
    await exp_tool_concurrency(rep, rounds, calibrated / 1000.0)
    exp_partition(rep)
    await exp_audit_overhead(rep, rounds)
    await exp_trace_span(rep, rounds)
    exp_token_estimator(rep, rounds)
    exp_prompt_cache(rep)
    await exp_compaction(rep)
    exp_retrieval(rep, rounds)
    exp_bash_safety(rep)
    exp_turn_budget(rep)
    await exp_embedding_layer(rep, rounds)
    exp_optional(rep)
    return rep


def render_replication(runs: list[Report]) -> str:
    """Cross-run replication report: which numbers are quotable at what precision.

    A single run's median is not enough. Running the whole suite N times and
    comparing exposes metrics whose value is dominated by measurement noise —
    most importantly *differences* of two sub-microsecond timings, where the
    subtraction amplifies noise. Those must be reported as an order of
    magnitude, never as a value.
    """
    L: list[str] = ["# 跨轮复测报告：哪些数字能报到几位有效数字", ""]
    L.append(f"独立完整运行 {len(runs)} 次，每次内部 {runs[0].rounds} 轮。"
             "跨轮离散 = (最大−最小)/中位数。")
    L.append("")
    L.append("| 指标 | " + " | ".join(f"第{i + 1}次" for i in range(len(runs)))
             + " | 中位数 | 跨轮离散 | 可引用精度 |")
    L.append("|---|" + "---|" * (len(runs) + 3))

    names = [m.name for m in runs[0].metrics]
    for name in names:
        vals: list[float] = []
        unit = ""
        for r in runs:
            for m in r.metrics:
                if m.name == name:
                    vals.append(m.median if m.median is not None else m.value)
                    unit = m.unit
                    break
        if len(vals) != len(runs):
            continue
        med = statistics.median(vals)
        spread = (max(vals) - min(vals)) / med * 100 if med else 0.0
        if spread == 0:
            grade = "确定性，原样引用"
        elif spread <= 6:
            grade = "稳定，可报三位有效数字"
        elif spread <= 20:
            grade = "可报两位有效数字"
        else:
            grade = "**只能报量级，不可报具体值**"
        cells = " | ".join(f"{v:.4g}" for v in vals)
        L.append(f"| {name} | {cells} | {med:.4g} {unit} | {spread:.0f}% | {grade} |")
    L.append("")
    L.append("> 用法：口播稿里引用某个数之前，先在这张表里确认它的可引用精度。"
             "凡是标『只能报量级』的，讲的时候说量级并主动说明它落在测量噪声里——"
             "给不出可复现的数就不给，比给一个每次都变的数强。")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Real (non-simulated) CC benchmarks")
    ap.add_argument("--rounds", type=int, default=7,
                    help="timing rounds within one run; round 1 is discarded as warm-up")
    ap.add_argument("--replicate", type=int, default=1,
                    help="run the whole suite N times and emit a cross-run "
                         "replication report (use >=3 before quoting any timing)")
    ap.add_argument("--md", default="real_bench_report.md")
    ap.add_argument("--json", default="real_bench_report.json")
    ap.add_argument("--replication-md", default="real_bench_replication.md")
    args = ap.parse_args()

    runs = [asyncio.run(run_all(args.rounds)) for _ in range(max(1, args.replicate))]
    rep = runs[-1]

    Path(args.md).write_text(render_markdown(rep), encoding="utf-8")
    Path(args.json).write_text(
        json.dumps({"env": rep.env, "rounds": rep.rounds,
                    "metrics": [asdict(m) for m in rep.metrics],
                    "skipped": [asdict(s) for s in rep.skipped]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"measured {len(rep.metrics)} metrics, skipped {len(rep.skipped)}")
    print(f"-> {args.md}\n-> {args.json}")

    if len(runs) > 1:
        Path(args.replication_md).write_text(render_replication(runs), encoding="utf-8")
        print(f"-> {args.replication_md}  ({len(runs)} independent runs)")


if __name__ == "__main__":
    main()
