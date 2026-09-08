"""JSONL storage for self-improvement dry-run reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from cc.self_improve.models import SelfImproveRun


class SelfImproveReportStorage:
    """Append-only local report storage for read-only UI/API consumption."""

    def __init__(self, base_dir: str = "~/.cc/self_improve_reports") -> None:
        self._base_dir = Path(base_dir).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._base_dir / "reports.jsonl"

    async def save(self, run: SelfImproveRun) -> None:
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(run.to_json() + "\n")

    def _iter_lines(self) -> Iterator[str]:
        if not self._path.is_file():
            return
        with open(self._path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    async def list_reports(self, limit: int = 20, offset: int = 0) -> list[SelfImproveRun]:
        reports: list[SelfImproveRun] = []
        for line in self._iter_lines():
            try:
                reports.append(SelfImproveRun.from_json(line))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        reports.sort(key=lambda item: item.created_at, reverse=True)
        return reports[offset : offset + limit]

    async def get_report(self, run_id: str) -> SelfImproveRun | None:
        for report in await self.list_reports(limit=1000):
            if report.run_id == run_id:
                return report
        return None
