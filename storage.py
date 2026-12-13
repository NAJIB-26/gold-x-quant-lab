"""Deterministic run archive for the Gold X Quant Lab.

The archive is research memory only. It never changes a gate decision and it
never treats narrative forecasts as validated trading signals.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ARCHIVE_DIR = Path("artifacts/runs")


def _safe_run_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", value.strip())
    if not cleaned:
        raise ValueError("run_id must contain at least one safe character")
    return cleaned


class QuantLabArchive:
    """Persist and retrieve compact, auditable summaries of research runs."""

    def __init__(self, base_path: str | os.PathLike[str] | None = None) -> None:
        configured = base_path or os.getenv("QUANT_LAB_ARCHIVE_DIR")
        self.base_path = Path(configured) if configured else DEFAULT_ARCHIVE_DIR
        self.base_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False
            ) as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
                temporary = Path(handle.name)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def save_run(self, run_id: str, data: dict[str, Any]) -> Path:
        """Atomically save one run summary and return its result path."""
        safe_id = _safe_run_id(run_id)
        payload = dict(data)
        payload.setdefault("run_id", run_id)
        payload.setdefault("archived_at_utc", datetime.now(timezone.utc).isoformat())
        path = self.base_path / safe_id / "result.json"
        self._write_json(path, payload)
        return path

    def _iter_runs(self) -> Iterable[tuple[str, dict[str, Any]]]:
        if not self.base_path.exists():
            return
        for result_path in sorted(self.base_path.glob("*/result.json"), reverse=True):
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    yield result_path.parent.name, payload
            except (OSError, json.JSONDecodeError):
                # A corrupt historical record must not stop a new research run.
                continue

    def get_previous_experiences(
        self, hypothesis_keywords: Iterable[str], limit: int = 20
    ) -> list[dict[str, Any]]:
        """Return matching historical summaries, newest archive entries first."""
        if limit < 1:
            return []
        keywords = {str(item).strip().casefold() for item in hypothesis_keywords if str(item).strip()}
        matches: list[dict[str, Any]] = []
        for archive_id, payload in self._iter_runs():
            searchable = " ".join(
                str(payload.get(field, ""))
                for field in ("hypothesis", "summary", "outcome_summary", "decision")
            ).casefold()
            if keywords and not any(keyword in searchable for keyword in keywords):
                continue
            matches.append({
                "run_id": payload.get("run_id", archive_id),
                "archived_at_utc": payload.get("archived_at_utc"),
                "decision": payload.get("decision"),
                "overall_status": payload.get("overall_status"),
                "hypothesis": payload.get("hypothesis"),
                "summary": payload.get("summary"),
                "source_path": str(self.base_path / archive_id / "result.json"),
            })
            if len(matches) >= limit:
                break
        return matches
