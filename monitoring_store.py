"""Append-only storage for monitoring artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from monitoring_models import DailyReport, MonitoringAlert, MonitoringSnapshot
from monitoring_reporting import render_markdown, report_json


class MonitoringStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_snapshot(self, snapshot: MonitoringSnapshot) -> Path:
        path = self.root / snapshot.monitoring_run_id / "monitoring_snapshot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_once(path, snapshot.to_dict())
        return path

    def save_alerts(self, run_id: str, alerts: list[MonitoringAlert]) -> Path:
        path = self.root / run_id / "alerts.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_keys: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing_keys.add(str(json.loads(line).get("dedupe_key")))
        with path.open("a", encoding="utf-8") as handle:
            for alert in alerts:
                if alert.dedupe_key in existing_keys:
                    continue
                handle.write(json.dumps(alert.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
                existing_keys.add(alert.dedupe_key)
        return path

    def save_report(self, report: DailyReport) -> tuple[Path, Path]:
        directory = self.root / report.report_date / f"v{report.report_version}"
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / "daily_report.json"
        markdown_path = directory / "daily_report.md"
        self._write_once(json_path, report.to_dict())
        if not markdown_path.exists():
            markdown_path.write_text(render_markdown(report), encoding="utf-8")
        return json_path, markdown_path

    @staticmethod
    def _write_once(path: Path, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != encoded:
                raise FileExistsError(f"immutable monitoring artifact already exists: {path}")
            return
        path.write_text(encoded, encoding="utf-8")
