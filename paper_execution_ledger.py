"""Append-only JSONL ledger for paper execution events."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from paper_execution_models import PaperExecutionEvent


class PaperExecutionLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._events: list[dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._events.append(json.loads(line))

    @property
    def last_hash(self) -> str | None:
        return self._events[-1].get("event_hash") if self._events else None

    def _existing(self, run_id: str, entity_id: str, event_type: str) -> PaperExecutionEvent | None:
        for item in self._events:
            if item.get("run_id") == run_id and item.get("entity_id") == entity_id and item.get("event_type") == event_type:
                return PaperExecutionEvent(**item)
        return None

    def append(
        self,
        *,
        run_id: str,
        entity_id: str,
        event_type: str,
        payload: dict[str, Any],
        source_timestamp: str | None = None,
        event_time_utc: str | None = None,
    ) -> PaperExecutionEvent:
        existing = self._existing(run_id, entity_id, event_type)
        if existing:
            return existing
        event_time_utc = event_time_utc or datetime.now(timezone.utc).isoformat()
        event_id = f"evt_{len(self._events) + 1:08d}"
        body = {
            "event_id": event_id,
            "run_id": run_id,
            "entity_id": entity_id,
            "event_type": event_type,
            "event_time_utc": event_time_utc,
            "source_timestamp": source_timestamp,
            "payload": payload,
            "previous_event_hash": self.last_hash,
            "paper_only": True,
            "live_execution_allowed": False,
        }
        encoded = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        body["event_hash"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        event = PaperExecutionEvent(**body)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
        self._events.append(event.to_dict())
        return event

    def all(self) -> list[PaperExecutionEvent]:
        return [PaperExecutionEvent(**item) for item in self._events]

    def verify_chain(self) -> list[str]:
        errors: list[str] = []
        previous = None
        for item in self._events:
            if item.get("previous_event_hash") != previous:
                errors.append(f"broken previous hash at {item.get('event_id')}")
            body = {key: item[key] for key in item if key not in {"event_hash"}}
            encoded = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            expected = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            if item.get("event_hash") != expected:
                errors.append(f"invalid event hash at {item.get('event_id')}")
            previous = item.get("event_hash")
        return errors
