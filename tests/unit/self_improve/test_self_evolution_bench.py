from __future__ import annotations

import asyncio
from pathlib import Path

from cc.bench.self_evolution_bench import _load_cases, run_benchmark


def test_self_evolution_benchmark_meets_all_thresholds() -> None:
    cases_path = Path("tests/eval/self_evolution_cases.yaml")
    metrics = asyncio.run(run_benchmark(_load_cases(cases_path)))

    failures = [
        f"{metric.name}: {metric.value}{metric.unit} {metric.comparator} {metric.threshold}{metric.unit}"
        for metric in metrics
        if not metric.passed
    ]
    assert not failures, "\n".join(failures)
